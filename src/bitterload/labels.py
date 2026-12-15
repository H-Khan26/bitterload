"""Published bitter-threshold measurements, one record per measurement, from four sources.

A record is one published statement about one peptide: a numeric human bitter threshold, a
bitter class without a number, or a concentration tasted without bitterness. Records keep the
reference of the paper that made the measurement, not of the compilation that copied it, so
duplicates can be traced and the splits can hold out whole studies.

Thresholds are log10 mol/L throughout. Peptides tested and found not bitter are right-censored
at the highest concentration tested, never a negative class.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import stats

from bitterload import chem, paths, predict, registry, runs, schema, splits

BPS = ("bps-dump", "BPS_20AUG_all.csv")
CURATED_SOURCES = ("xu-chung2019", "rohrl2026", "kuhfeld2023")
LICENCE_TIER = {"bps-dump": "B", "xu-chung2019": "A", "rohrl2026": "A", "kuhfeld2023": "A"}
COPY_TOLERANCE = 0.3  # log10 units two copies of one measurement may differ by before it counts

# BPS rows whose own figure is wrong, keyed by (sequence, printed figure). Their digits are a
# thousand times the BPS rows WF 0,102, WL 0,403 and WP 0,519, and the primary papers disagree.
BAD_VALUES = {
    ("FY", "102,000"): "bad value: 102 mmol/L is 1000x WF's 0,102; Wieser 1976 via two "
    "compilations gives 0.74 mM",
    (
        "GE",
        "403,000",
    ): "bad value: 403 mmol/L is 1000x WL's 0,403; Ohyama 1988 Table I gives 1.5 mM",
    ("GF", "519,000"): "bad value: 519 mmol/L is 1000x WP's 0,519; Otagiri 1985 and Ishibashi "
    "1987b give 1.2 mM, Wieser 1976 15-17 mM",
}

# Listed entries that are not what their sequence says, or whose value is not in its source,
# keyed by (source, sequence).
WRONG_ENTRIES = {
    ("kuhfeld2023", "DLL"): "branched Asp(Leu)2 of Ohyama 1988 Table I, not the linear tripeptide",
    ("kuhfeld2023", "ELL"): "branched Glu(Leu)2 of Ohyama 1988 Table I, not the linear tripeptide",
    ("xu-chung2019", "DLL"): "branched Asp(Leu)2 of Ohyama 1988 Table I, not the linear tripeptide",
    ("xu-chung2019", "ELL"): "branched Glu(Leu)2 of Ohyama 1988 Table I, not the linear tripeptide",
    ("kuhfeld2023", "PPFL"): "25 umol/L is not in its cited Shinoda 1986b, whose only 0.025 mM "
    "value is RGPPFI's; it sits 2 log below similar tetrapeptides",
}

# Ney 1971, "Voraussage der Bitterkeit von Peptiden aus deren Aminosaeurezusammensetzung", is
# a prediction paper: a value BPS credits to it has an unknown source and stays a label only.
NEY_1971 = "10.1007/BF01879606"
UNKNOWN_SOURCE = "unknown: credited to Ney 1971, a prediction paper"

# Cheese-table rows that print fewer numbers than they cite papers but whose value for one
# laboratory is known from that laboratory's own paper: DIKQM's 60 umol/L is Sebald 2020's
# supplement Table S1.
KNOWN_RANGE_ENDS = {"DIKQM": (60.0, "Sebald et al. 2020")}

# Only table 2.5's ranges are known to run in the order of their cited papers (second reading,
# 2026-12-15: PF's 38000 is Shinoda 1986a's 38.0 mM). Group III's ranges carry no such evidence,
# so they are not split between papers.
ORDERED_RANGE_TABLES = ("2.5",)
MAX_TASTED_MMOL = 100.0  # above this a "tasted up to" figure is not a concentration in mmol/L

# BPS names a food in three free-text columns; this maps the finest one to the schema vocabulary.
FOOD_SOURCE = {
    "milk-dervied food": ("dairy", False),
    "whey protein": ("dairy", False),  # BPS files whey under plant-derived; it is dairy
    "soya products": ("legume", True),
    "pea": ("legume", True),
    "peanut": ("legume", True),
    "maize": ("cereal", True),
    "rice": ("cereal", True),
    "cocoa beans": ("other", True),
    "papain": ("unspecified", False),  # an enzyme, not a food: the substrate is not named
    "mushroom": ("other", False),
    "yeast extract": ("other", False),
    "fish-derived food": ("other", False),
    "meat-derived food": ("other", False),
    "divers food proteins": ("other", False),
    "not specified food": ("unspecified", False),
    "unknown": ("unspecified", False),
}

# Citations resolved to DOIs from BPS rows that name exactly one reference and one DOI, plus the
# cheese compilation's own references. Unresolved citations become "cite:<key>" reference groups.
DOI_BY_CITATION = {
    "alim 2019": "10.1002/jsfa.9705",
    "asao 1987": "10.1021/jm00393a031",
    "belitz 1971": "10.5555/19720490434",
    "belitz and sparrer 1971": "10.5555/19720490434",
    "broadbent 1998": "10.3168/jds.S0022-0302(98)75581-X",
    "bumberger 1993": "10.1007/bf01202693",
    "christa 2022": "10.1021/acs.jafc.2c02623",
    "guigoz and solms 1974": "10.1093/chemse/2.1.71",
    "hamilton 1974": "10.1080/00021369.1974.10861162",
    "hashizume 2007": "10.3136/fstr.13.270",
    "hashizume 2012": "10.1271/bbb.120046",
    "hillmann 2016": "10.1021/acs.jafc.6b00112",
    "ishibashi 1987a": "10.1271/bbb1961.51.2389",
    "ishibashi 1987b": "10.1271/bbb1961.51.3309",
    "isibashi 1987b": "10.1271/bbb1961.51.3309",  # the compilation's spelling
    "ishibashi 1988a": "10.1080/00021369.1988.10868631",
    "ishibashi 1988b": "10.1271/bbb1961.52.95",
    "ishibashi 1988c": "10.1080/00021369.1988.10868743",
    "ishibashi 1988": "10.1271/bbb1961.52.95",
    "junger 2022": "10.1021/acs.jafc.2c01688",
    "kanehisa 1984a": "10.1246/bcsj.57.301",
    "kanehisa 1984b": "10.1246/bcsj.57.97",
    "kanehisa 1984c": "10.1246/bcsj.57.819",
    "karametsi 2014": "10.1021/jf5020654",
    "kim 1999": "10.1271/bbb.63.2069",
    "kim 2003": "10.1111/j.1365-2621.2003.tb07039.x",
    "kim 2008": "10.1021/jf7036664",
    "krah 2018": "mediatum.ub.tum.de/1402546",
    "lee 1996": "10.3168/jds.S0022-0302(96)76512-8",
    "lemieux and simard 1992": "10.1051/lait:1992426",
    "li 2020": "10.1021/acs.jafc.0c04513",
    "liu 2014": "10.1021/jf4019728",
    "liu 2015": "10.1002/jsfa.7058",
    "matoba 1970": "10.1080/00021369.1970.10859753",
    "mercier 1971": "10.1111/j.1432-1033.1971.tb01590.x",
    "minamiura 1972": "10.1271/bbb1961.36.588",
    "miyake 1983": "10.1246/bcsj.56.1678",
    "miyake 1984a": "10.1246/bcsj.57.1163",
    "miyake 1984b": "10.1246/bcsj.57.815",
    "monnet 1986": "10.1111/j.1574-6968.1986.tb01681.x",
    "nakatani 1994": "10.1246/bcsj.67.438",
    "ney 1971": "10.1007/BF01879606",
    "nishimura 1988": "10.1080/87559128809540828",
    "noguchi 1975": "10.1021/jf60197a003",
    "nosho 1985": "10.1271/bbb1961.49.1829",
    "ohyama 1988": "10.1271/bbb1961.52.871",
    "otagiri 1983": "10.1246/bcsj.56.1116",
    "otagiri 1984": "10.1246/bcsj.57.90",
    "otagiri 1985": "10.1271/bbb1961.49.1019",
    "park 2002": "10.1046/j.1444-2906.2002.00511.x",
    "pelissier 1974": "rnd.edpsciences.org/ABABB_0003-388X_1974_14_2_ART0011",
    "richter 2022": "10.1021/acs.jafc.2c05228",
    "salger 2019": "10.1021/acs.jafc.9b00905",
    "scharbert 2005": "10.1021/jf050294d",
    "salger 2020": "mediatum.ub.tum.de/1536670",
    "schindler 2011": "10.1021/jf2041593",
    "sebald 2018": "10.1021/acs.jafc.8b04479",
    "sebald 2019": "10.1021/acs.jafc.8b04479",
    "sebald 2020": "10.1021/acs.jafc.9b04581",
    "shigenaga 1984": "10.1246/bcsj.57.103",
    "shinoda 1985": "10.1271/bbb1961.49.2587",
    "shinoda 1986a": "10.1271/bbb1961.50.1247",
    "shinoda 1986b": "10.1271/bbb1961.50.1255",
    "shinoda 1986c": "10.1271/bbb1961.50.1785",
    "shinoda 1987": "10.1271/bbb1961.51.2103",
    "stark 2006": "10.1021/jf0608726",
    "tamura 1989": "10.1080/00021369.1989.10869317",
    "tamura 1990": "10.1271/bbb1961.54.1401",
    "toelstede 2008a": "10.1021/jf7036533",
    "toelstede and hofmann 2008a": "10.1021/jf7036533",
    "toelstede & hofmann 2008a": "10.1021/jf7036533",
    "toelstede 2008b": "10.1021/jf800552n",
    "toelstede and hofmann 2008b": "10.1021/jf800552n",
    "toelstede 2009a": "10.1021/jf803376d",
    "wieser 1976": "10.1007/BF01106329",
    "wieser belitz 1975": "10.1007/BF01135779",
    "zhu 2020": "10.1111/ijfs.14271",
}

# A citation in the BPS reference column followed by a bracketed note of its own value.
ALTERNATIVE_VALUE = re.compile(r"([A-Za-zÃ¤Ã¶Ã¼Ã©,.&' -]+?\(?\d{4}[a-c+\d ]*\)?)\s*\[([^\]]+)\]")

# Reviews and compilations: they report other people's measurements without being the source.
COMPILATIONS = (
    "10.1051/lait:1992426",  # Lemieux & Simard 1992, the cheese review
    "10.3390/molecules24152846",  # Xu & Chung 2019
    "10.1080/10408398.2023.2220792",  # Kuhfeld et al. 2023
    # Asao et al. 1987 is a QSAR study over thresholds taken from the literature: its log(1/T)
    # values sit within 0.03 log of Wieser & Belitz for 20 dipeptides, which is a copy, not a
    # repeat. Both compilations that carry these numbers trace back to it.
    "10.1021/jm00393a031",
    NEY_1971,
    UNKNOWN_SOURCE,
)

# References a noise pair may rest on without its value being traceable to the paper itself.
# BPS and the cheese table map "Guigoz and Solms 1974" to their 1976 review in Chemical Senses;
# Crossref holds no 1974 paper by them, and the cheese table's LW figure is the antilog of a
# QSAR dataset's log(1/T), so the pair it forms is reported as unverified.
UNVERIFIED_REFERENCES = {
    "10.1093/chemse/2.1.71": "Guigoz and Solms 1974 is mapped to their 1976 review; the 1974 "
    "paper is not in Crossref and the value is not traced to it",
}

# Which laboratory stands behind a reference. Papers from one group are not independent repeats:
# Sebald 2018 and Sebald 2020 publish the same panel's thresholds twice, and the Okai group in
# Hiroshima produced most of the 1983-1988 synthetic-peptide series. A reference that is not
# listed is its own laboratory.
LAB_BY_REFERENCE = {
    "10.1021/jm00393a031": "fujita",  # Asao, Iwamura, Akamatsu & Fujita
    # Wieser & Belitz, Bumberger & Belitz and the DFLC in-house data are one Garching laboratory.
    "10.1007/BF01106329": "belitz",
    "10.1007/BF01135779": "belitz",
    "10.5555/19720490434": "belitz",  # Belitz & Sparrer
    "10.1007/bf01202693": "belitz",  # Bumberger & Belitz 1993
    "in-house:dflc-1995": "belitz",  # Bumberger 1995, Deutsche Forschungsanstalt, Garching
    "10.1093/chemse/2.1.71": "solms",  # Guigoz & Solms, Nestle
    "10.1002/jsfa.7058": "liu",
    "10.1021/jf7036664": "kim",
    "10.1111/j.1365-2621.2003.tb07039.x": "kim",
    "10.1021/jf5020654": "peterson",
    "10.1080/00021369.1974.10861162": "hamilton",
    "in-house:bps-project": "bps-project",
    "10.1021/acs.jafc.5c10819": "tum-dawid",  # Rohrl et al., potato hydrolysate
    **{
        doi: "hofmann"  # TUM chair of food chemistry and its predecessors
        for doi in (
            "10.1021/acs.jafc.8b04479",
            "10.1021/acs.jafc.9b04581",
            "10.1021/jf7036533",
            "10.1021/jf800552n",
            "10.1021/jf803376d",
            "10.1021/jf0608726",
            "10.1021/jf2041593",
            "10.1021/acs.jafc.6b00112",
            "10.1021/acs.jafc.9b00905",
            "mediatum.ub.tum.de/1536670",
            "mediatum.ub.tum.de/1685970",
            "mediatum.ub.tum.de/1402546",
            "10.1021/acs.jafc.2c01688",
            "10.1021/acs.jafc.2c02623",
            "10.1021/acs.jafc.2c05228",
            "10.1021/jf071276u",
        )
    },
    **{
        doi: "okai"  # Okai and co-workers, Hiroshima
        for doi in (
            "10.1271/bbb1961.51.2389",
            "10.1271/bbb1961.51.3309",
            "10.1080/00021369.1988.10868631",
            "10.1271/bbb1961.52.95",
            "10.1080/00021369.1988.10868743",
            "10.1080/00021369.1987.10868411",
            "10.1080/00021369.1989.10869317",
            "10.1271/bbb1961.49.1019",
            "10.1271/bbb1961.49.1829",
            "10.1271/bbb1961.49.2587",
            "10.1271/bbb1961.50.1247",
            "10.1271/bbb1961.50.1255",
            "10.1271/bbb1961.50.1785",
            "10.1271/bbb1961.51.2103",
            "10.1271/bbb1961.52.871",
            "10.1271/bbb1961.54.1401",
            "10.1246/bcsj.56.766",
            "10.1246/bcsj.56.1116",
            "10.1246/bcsj.56.1678",
            "10.1246/bcsj.57.90",
            "10.1246/bcsj.57.97",
            "10.1246/bcsj.57.103",
            "10.1246/bcsj.57.301",
            "10.1246/bcsj.57.815",
            "10.1246/bcsj.57.819",
            "10.1246/bcsj.57.1163",
            "10.1246/bcsj.67.438",
        )
    },
}


def laboratory(reference: str) -> str:
    """The research group a reference comes from; an unlisted reference is its own group."""
    return LAB_BY_REFERENCE.get(reference, f"lab:{reference}")


@dataclass(frozen=True)
class Labels:
    """The label table with everything a run record needs to explain it."""

    records: pd.DataFrame
    exclusions: pd.DataFrame


def reference_key(text: str) -> str:
    """Normalise a printed citation to '<first author> <year>' in lower case."""
    cleaned = (
        text.replace("Ã¤", "a")
        .replace("Ã¶", "o")
        .replace("Ã¼", "u")
        .replace("Ã©", "e")
        .replace("ÃŸ", "ss")
        .replace("é", "e")
        .replace("ü", "u")
    )
    cleaned = re.sub(r"\s+", " ", cleaned.replace("\n", " ")).strip()
    match = re.match(r"^([A-Za-z,.&' -]+?)\s*,?\s*\(?(\d{4})\s*([a-c])?", cleaned)
    if not match:
        return ""
    author = match.group(1).lower()
    author = author.replace("et al", "").replace(".", "").replace(",", "").strip()
    author = re.sub(r"\s+", " ", author)
    return f"{author} {match.group(2)}{match.group(3) or ''}".strip()


def resolve(citation: str) -> tuple[str, str]:
    """(reference id, printed citation) for a citation string; ids are DOIs where known."""
    key = reference_key(citation)
    if not key:
        return "", citation.strip()
    return DOI_BY_CITATION.get(key, f"cite:{key}"), citation.strip()


def _doi_id(url: str) -> str:
    """The DOI (or a stable stand-in) inside a BPS doi column."""
    text = url.strip().strip("\u00a0").strip()  # some BPS cells open with a no-break space
    match = re.search(r"10\.\d{4,9}/[^\s\u00a0\u00c2]+", text)
    if match:
        return match.group(0).rstrip(".,;")
    if "ABABB_0003-388X_1974_14_2_ART0011" in text:
        return "rnd.edpsciences.org/ABABB_0003-388X_1974_14_2_ART0011"  # Pelissier 1974
    if "mediatum" in text:
        return "mediatum.ub.tum.de/" + re.sub(r"\D", "", text.rpartition("/")[2] or text)
    if text.startswith("in-house data (Deusche"):
        return "in-house:dflc-1995"
    if text.startswith("in-house data"):
        return "in-house:bps-project"
    if text.lower().startswith("patent"):
        return "patent:EP2496097A1"
    return text[:60]


def _number(text: str) -> float | None:
    """A BPS concentration in mmol/L; commas are decimal points, ranges give their mean."""
    value = text.strip().replace(" ", "")
    if not value or value in {"-", "nan"}:
        return None
    value = value.replace(",", ".")
    parts = re.findall(r"\d+\.?\d*", value)
    if not parts:
        return None
    numbers = [float(p) for p in parts]
    if len(numbers) == 1:
        return numbers[0]
    return math.exp(sum(math.log(n) for n in numbers if n > 0) / len([n for n in numbers if n > 0]))


def _tested_up_to(text: str) -> float | None:
    """The concentration a '>x' cell says was tasted without bitterness, in its printed unit.

    Only the number after '>' counts: "no or >4 (solubility max. in H2O pH 5.7)" is 4.
    """
    match = re.search(r">\s*(\d[\d.,]*)", text)
    return _number(match.group(1).rstrip(".,")) if match else None


def _log10_m(mmol_per_l: float) -> float:
    return math.log10(mmol_per_l / 1000.0)


def canonical_form(sequence: str) -> str:
    """A listed entry without BPS's alpha-linkage prefix and hydrochloride suffix.

    BPS writes "\u03b1-EA" for the ordinary alpha-linked Glu-Ala, to set it apart from
    "\u03b3-EA", and "LE\u2219HCl" for the salt of LE; both are canonical peptides.
    """
    text = sequence.strip()
    text = re.sub("^(\u00ce\u00b1|\u03b1)-(?=E)", "", text)
    return re.sub("(\u00e2\u02c6\u2122|\u2219|\\*)2?HCl$", "", text)


def exclusion_reason(sequence: str) -> str:
    """Why a listed entry is not a canonical peptide; empty when it is one."""
    text = canonical_form(sequence)
    if chem.is_canonical(text) and len(text) >= 2:
        return ""
    if len(text) == 1 and chem.is_canonical(text):
        return "free amino acid, not a peptide"
    if text.startswith("cyclo"):
        return "cyclic peptide"
    if re.fullmatch(r"\([A-Z]+\)\d", text):
        return "repeat notation, not a written-out sequence"
    if "[phos]" in text:
        return "modified residue: phosphoserine"
    if "pyroGlu" in text:
        return "modified residue: pyroglutamate"
    if text.endswith(("-OMe", "-COOC2H5")):
        return "esterified C terminus"
    if "X" in text and re.fullmatch(r"[A-Z]+", text):
        return "unknown residue X in the sequence"
    if re.search(r"(Nle|Nva|Orn|Tau|Ornithine|Cycloleucine)", text):
        return "non-protein amino acid"
    if re.search(r"\b(D-|Lac|Suc|Ac-|SO|sulfoxid)", text):
        return "modified or non-protein residue"
    if re.match(r"^L-", text):
        return "non-protein amino acid"
    if re.fullmatch(r"[A-Za-z]+", text):
        return "a compound name, not a written-out sequence"
    if re.fullmatch(r"[A-Za-z0-9 ()\-,'.]+", text):
        return "not a written-out peptide sequence"
    return "non-canonical residues"


def _bps_value_kind(threshold: float | None, censored: float | None, micromolar: bool) -> str:
    """What a BPS row states about its peptide."""
    if threshold:
        return "exact"
    if censored:
        return "censored, read as umol/L" if micromolar else "censored"
    return "class only"


def _bps_rows() -> pd.DataFrame:
    frame = pd.read_csv(registry.require(*BPS), encoding="utf-8-sig", dtype=str).fillna("")
    frame.columns = [c.replace("ï»¿", "") for c in frame.columns]
    return frame


def _food(row: pd.Series) -> tuple[str, bool, str]:
    """(schema food source, plant flag, the detail BPS printed)."""
    detail = row["source2"].strip() or row["source1"].strip()
    food, plant = FOOD_SOURCE.get(detail, ("other", False))
    description = row["description of source"].strip()
    if description and food == "unspecified":
        food, plant = ("dairy", False) if "cheese" in description.lower() else (food, plant)
    return food, plant, "; ".join(p for p in (detail, description) if p)


def _bitter_value(note: str) -> float | None:
    """The bitter threshold in mmol/L a bracketed note states; None when it states another taste.

    "bitter: 6.2; kokumi: 1.5" gives 6.2, "18-22" gives the range's mean, and "umami 25",
    "sour 1.5" or "geschmacksmodulierend 2" give None.
    """
    text = note.lower().strip()
    if ">" in text:
        return None
    tagged = re.search(r"(?<!not )bitter:?\s*(\d[\d.,]*(?:\s*-\s*\d[\d.,]*)?)", text)
    if tagged:
        return _number(tagged.group(1).rstrip(".,"))
    if re.fullmatch(r"\d[\d.,]*(\s*-\s*\d[\d.,]*)?", text):
        return _number(text)
    return None


def _states(note: str, value: float) -> bool:
    """Whether a bracketed note prints this number, alone or as either end of a range."""
    text = note.lower()
    tagged = re.search(r"bitter:?\s*(\d[\d.,]*(?:\s*-\s*\d[\d.,]*)?)", text)
    printed = tagged.group(1) if tagged else text
    numbers = [float(n.replace(",", ".").rstrip(".")) for n in re.findall(r"\d[\d.,]*", printed)]
    return any(abs(n - value) <= 1e-9 * max(1.0, value) for n in numbers)


def _alternatives(reference_text: str) -> list[tuple[str, str]]:
    """(citation, bracketed note) pairs from the BPS reference column."""
    found = []
    for match in ALTERNATIVE_VALUE.finditer(reference_text):
        found.append((match.group(1).strip(" ;,"), match.group(2).strip()))
    return found


def bps_records() -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Measurement records and exclusions from BPS-1000 as deposited."""
    rows = _bps_rows()
    records: list[dict[str, object]] = []
    exclusions: list[dict[str, str]] = []
    for index, row in rows.iterrows():
        listed = row["amino acid sequence"].strip()
        sequence = canonical_form(listed)
        reason = exclusion_reason(listed)
        if reason:
            exclusions.append(
                {
                    "source": "bps-dump",
                    "entry": listed,
                    "reason": reason,
                    "taste": row["taste quality (1)"].strip(),
                }
            )
            continue
        quality = row["taste quality (1)"].strip()
        if quality == "not tested":
            exclusions.append(
                {
                    "source": "bps-dump",
                    "entry": sequence,
                    "reason": "listed as not tested",
                    "taste": quality,
                }
            )
            continue
        food, plant, detail = _food(row)
        dois = [_doi_id(row[f"doi{i}"]) for i in range(1, 9) if row[f"doi{i}"].strip()]
        reference = dois[0] if dois else ""
        threshold = _number(row["BTT [mmol/L]"])
        bad = BAD_VALUES.get((sequence, row["BTT [mmol/L]"].strip()))
        if bad:
            # The row's own figure is dropped; values its notes credit to other papers stay.
            exclusions.append(
                {"source": "bps-dump", "entry": sequence, "reason": bad, "taste": quality}
            )
            threshold = None
        citations = re.sub(r"\s+", " ", row["References (red=not found)"]).strip()
        stated: list[tuple[tuple[str, str], str, float]] = []
        for citation, note in _alternatives(citations):
            ids, value = resolve(citation), _bitter_value(note)
            if ids[0] and value:
                stated.append((ids, note, value))
        # BPS fills the threshold column from whichever citation it trusts, often not the first:
        # the value belongs to the citation whose bracketed note prints it. Where none does and
        # the first DOI's own note states another value, the column's source is unknown.
        attribution = "first DOI"
        if threshold and quality == "bitter":
            owner = [ids[0] for ids, note, _ in stated if _states(note, threshold)]
            if owner:
                reference, attribution = owner[0], "the citation whose note prints it"
            elif any(ids[0] == reference for ids, _, _ in stated):
                reference, attribution = "", "unknown: the first DOI's note states another value"
        tasted = row["Taste threshold [mmol/L]"].strip()
        censored = _tested_up_to(tasted)
        # BPS heads this column mmol/L but copies the cheese studies' umol/L figures into it:
        # ">1960" for NYYQQKPVA is the 1960 umol/L the compilation prints. Nothing in these
        # studies was tasted above MAX_TASTED_MMOL, so a larger figure is read as umol/L.
        read_as_micromolar = censored is not None and censored > MAX_TASTED_MMOL
        if censored is not None and read_as_micromolar:
            censored /= 1000.0
        other_taste = _number(tasted) if (">" not in tasted and quality == "not bitter") else None
        base = {
            "peptide": sequence,
            "bitter": quality == "bitter",
            "log10_threshold_m": (
                _log10_m(threshold) if (threshold and quality == "bitter") else None
            ),
            "tested_up_to_log10_m": _log10_m(censored) if censored else None,
            "source": "bps-dump",
            "reference": reference,
            "food_source": food,
            "licence_tier": "B",
            "record_id": f"bps-dump:{row['index']}",
            "reference_citation": citations,
            "reference_kind": "original" if reference else "unattributed",
            "co_references": " ".join(d for d in dois if d != reference),
            "value_kind": _bps_value_kind(threshold, censored, read_as_micromolar),
            "raw_value": row["BTT [mmol/L]"].strip() or tasted,
            "other_taste_threshold_mmol_l": other_taste,
            "food_detail": detail,
            "plant_source": plant,
            "note": "; ".join(
                part
                for part in (
                    row["Comment to sensory test or"].strip(),
                    "assumed: stated in a mmol/L column, read as umol/L"
                    if read_as_micromolar
                    else "",
                    f"threshold attributed to {attribution}" if attribution != "first DOI" else "",
                )
                if part
            ),
        }
        if not bad:
            records.append(base)
        # A bracketed number beside a citation is that paper's own value for the same peptide.
        for (identifier, printed), note, value in stated:
            if base["log10_threshold_m"] is not None and identifier == reference:
                continue
            records.append(
                {
                    **base,
                    "bitter": True,
                    "log10_threshold_m": _log10_m(value),
                    "tested_up_to_log10_m": None,
                    "reference": identifier,
                    "record_id": f"bps-dump:{row['index']}:{reference_key(printed) or index}",
                    "reference_citation": printed,
                    "reference_kind": "original",
                    "co_references": "",
                    "value_kind": "exact, from the reference column",
                    "raw_value": note,
                    "other_taste_threshold_mmol_l": None,
                }
            )
    return records, exclusions


def xu_chung_records() -> list[dict[str, object]]:
    """Records from the Xu & Chung compilation; it states no reference per row."""
    frame = pd.read_csv(paths.CURATED / "xu-chung2019" / "thresholds.csv", comment="#")
    records = []
    for index, row in frame.iterrows():
        records.append(
            {
                "peptide": str(row["seq"]).strip(),
                "bitter": True,
                "log10_threshold_m": -float(row["log_inv_T_M"]),
                "tested_up_to_log10_m": None,
                "source": "xu-chung2019",
                "reference": "10.3390/molecules24152846",
                "food_source": "unspecified",
                "licence_tier": "A",
                "record_id": f"xu-chung2019:{index}",
                "reference_citation": "Xu & Chung 2019, compiled from earlier literature",
                "reference_kind": "compilation",
                "co_references": "",
                "value_kind": "exact, as log10(1/T)",
                "raw_value": f"log(1/T)={row['log_inv_T_M']}",
                "other_taste_threshold_mmol_l": None,
                "food_detail": f"table {row['table']}",
                "plant_source": False,
                "note": "",
            }
        )
    return records


def rohrl_records() -> list[dict[str, object]]:
    """Records from the potato hydrolysate paper: thresholds in umol/L."""
    frame = pd.read_csv(paths.CURATED / "rohrl2026" / "thresholds.csv", comment="#")
    records = []
    for index, row in frame.iterrows():
        micromolar = float(row["bitter_threshold_umol_per_L"])
        records.append(
            {
                "peptide": str(row["sequence"]).strip(),
                "bitter": True,
                "log10_threshold_m": math.log10(micromolar * 1e-6),
                "tested_up_to_log10_m": None,
                "source": "rohrl2026",
                "reference": "10.1021/acs.jafc.5c10819",
                "food_source": "potato",
                "licence_tier": "A",
                "record_id": f"rohrl2026:{index}",
                "reference_citation": "Rohrl et al. 2026",
                "reference_kind": "original",
                "co_references": "",
                "value_kind": "exact",
                "raw_value": f"{micromolar} umol/L",
                "other_taste_threshold_mmol_l": None,
                "food_detail": "potato hydrolysate KH4",
                "plant_source": True,
                "note": "",
            }
        )
    return records


def _kuhfeld_value(printed: str) -> tuple[list[float], float | None, bool, str]:
    """(thresholds in mmol/L as printed, concentration tasted mmol/L, bitter, value kind).

    A range is returned as its printed numbers in printed order: the compilation's ranges span
    sources and are not ordered low to high, so they are never averaged here.
    """
    text = printed.strip()
    if not text or text == "-":
        return [], None, True, "class only"
    if text.endswith("e") or text.upper().startswith("NB"):
        return [], None, False, "non-bitter, no concentration stated"
    if text.endswith("f"):
        return [], None, True, "intensity rating, not a threshold"
    numbers = [float(n.replace(",", "")) / 1000.0 for n in re.findall(r"\d[\d,]*\.?\d*", text)]
    if not numbers:
        return [], None, True, "class only"
    if ">" in text:
        return [], numbers[0], False, "censored"
    return numbers, None, True, "exact" if len(numbers) == 1 else "range"


def cited_papers(text: str) -> list[str]:
    """The papers a cheese-table reference cell cites, one 'Author year' each, in order.

    "*", "#" and "dagger" mark secondary and QSAR sources and are not papers of their own;
    "Toelstede and Hofmann 2008a,b" is two papers, as is "Sebald et al. 2018, 2020".
    """
    papers = []
    for part in re.split(r"[;|]", text):
        cleaned = re.sub("[*#†]", "", part).strip(" :,")
        match = re.match(r"^(.*?)(\d{4}.*)$", cleaned)
        if not match:
            continue
        author, years, year = match.group(1).strip().rstrip(","), match.group(2), ""
        for token in re.findall(r"\d{4}[a-c]?|\b[a-c]\b", years):
            year = token[:4] if token[0].isdigit() else year
            papers.append(f"{author} {token if token[0].isdigit() else year + token}")
    return papers


def kuhfeld_records() -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    """Records from the cheese compilation, attributed to its first primary reference."""
    frame = pd.read_csv(paths.CURATED / "kuhfeld2023" / "thresholds.csv", comment="#").fillna("")
    records: list[dict[str, object]] = []
    exclusions: list[dict[str, str]] = []
    for index, row in frame.iterrows():
        listed = str(row["sequence"]).strip()
        sequence = canonical_form(listed)
        reason = exclusion_reason(listed)
        if reason:
            exclusions.append(
                {
                    "source": "kuhfeld2023",
                    "entry": listed,
                    "reason": reason,
                    "taste": f"group {row['group']}",
                }
            )
            continue
        papers = cited_papers(str(row["primary_reference"]))
        numbers, censored, bitter, kind = _kuhfeld_value(str(row["printed_value"]))
        # Each value goes to its own paper. A single value is the first cited paper's; a range
        # printing one number per cited paper gives each number to its paper in order; a range
        # from a single paper is summarised by the geometric mean of its ends; any other range
        # stays out of the numeric labels and the row keeps only its bitter class.
        attributed: list[tuple[float | None, str, str]]
        if len(numbers) <= 1:
            attributed = [(numbers[0] if numbers else None, papers[0] if papers else "", kind)]
        elif len(papers) == len(numbers) and str(row["table"]) in ORDERED_RANGE_TABLES:
            attributed = [
                (value, paper, "one paper's value from a range across papers")
                for value, paper in zip(numbers, papers, strict=True)
            ]
        elif len(papers) == 1:
            mean = math.exp(sum(math.log(n) for n in numbers) / len(numbers))
            attributed = [(mean, papers[0], "range from one paper, geometric mean of its ends")]
        elif sequence in KNOWN_RANGE_ENDS:
            micromolar, paper = KNOWN_RANGE_ENDS[sequence]
            attributed = [(micromolar / 1000.0, paper, "that laboratory's own value")]
        else:
            attributed = [
                (None, papers[0] if papers else "", "range across papers, unattributable")
            ]
        for position, (threshold, citation, value_kind) in enumerate(attributed):
            reference, printed = resolve(citation) if citation else ("", "")
            records.append(
                {
                    "peptide": sequence,
                    "bitter": bitter,
                    "log10_threshold_m": _log10_m(threshold) if threshold else None,
                    "tested_up_to_log10_m": _log10_m(censored) if censored else None,
                    "source": "kuhfeld2023",
                    "reference": reference or "10.1080/10408398.2023.2220792",
                    "food_source": "dairy",
                    "licence_tier": "A",
                    "record_id": f"kuhfeld2023:{index}" + (f":{position}" if position else ""),
                    "reference_citation": printed,
                    "reference_kind": "original" if reference else "compilation",
                    "co_references": "",
                    "value_kind": value_kind,
                    "raw_value": str(row["printed_value"]),
                    "other_taste_threshold_mmol_l": None,
                    "food_detail": (
                        f"cheese group {row['group']}, {row['source_of_peptides']}".strip(", ")
                    ),
                    "plant_source": False,
                    "note": str(row["protein_origin"]),
                }
            )
    return records, exclusions


def measurements(records: pd.DataFrame) -> pd.DataFrame:
    """One row per (peptide, original reference): copies of the same measurement collapsed.

    A compilation that reports a value without naming whose measurement it is cannot be told
    apart from a copy, so it stays out of the independent set and is marked as a compilation.

    Where two sources copy one measurement with values more than COPY_TOLERANCE apart, one of
    them has mistranscribed it; the transcription this project made from the CC BY article
    (tier A) is kept and the other is left out of the value, not averaged into it.
    """
    numeric = records[records["log10_threshold_m"].notna()].copy()
    numeric["kept"] = True
    for _, group in numeric.groupby(["peptide", "reference"]):
        values = group["log10_threshold_m"]
        if float(values.max() - values.min()) <= COPY_TOLERANCE:
            continue
        if group["licence_tier"].nunique() < 2:
            continue
        numeric.loc[group.index[group["licence_tier"] != "A"], "kept"] = False
    superseded = numeric[~numeric["kept"]]
    numeric = numeric[numeric["kept"]]
    grouped = numeric.groupby(["peptide", "reference"], as_index=False).agg(
        log10_threshold_m=("log10_threshold_m", "mean"),
        spread_within_reference=("log10_threshold_m", lambda s: float(s.max() - s.min())),
        copies=("record_id", "count"),
        sources=("source", lambda s: " ".join(sorted(set(s)))),
        n_sources=("source", "nunique"),
        reference_kind=("reference_kind", "first"),
        citation=("reference_citation", "first"),
    )
    original = grouped["reference_kind"] == "original"
    grouped["independent"] = original & ~grouped["reference"].isin(COMPILATIONS)
    grouped["laboratory"] = [laboratory(r) for r in grouped["reference"]]
    dropped = set(zip(superseded["peptide"], superseded["reference"], strict=True))
    grouped["superseded_copies"] = [
        int((peptide, reference) in dropped)
        for peptide, reference in zip(grouped["peptide"], grouped["reference"], strict=True)
    ]
    return grouped.sort_values(["peptide", "reference"]).reset_index(drop=True)


def pool(records: pd.DataFrame) -> pd.DataFrame:
    """One row per peptide for modelling: independent measurements averaged, copies collapsed.

    status is one of threshold (a numeric label), bitter (bitter, no number), censored (no source
    reports it bitter and one states a concentration tasted without bitterness) and
    untested_concentration (not bitter, no concentration on record). Only threshold rows carry
    log10_threshold_m. A peptide one source calls bitter is never censored, whatever another
    source tasted it up to; no peptide is in that position today.
    """
    pooled = []
    per_reference = measurements(records)
    for key, rows in records.groupby("peptide"):
        peptide = str(key)
        values = per_reference[per_reference["peptide"] == peptide]
        independent = values[values["independent"]]
        chosen = independent if len(independent) else values
        censored = rows["tested_up_to_log10_m"].dropna()
        if len(chosen):
            status = "threshold"
        elif len(censored) and not rows["bitter"].any():
            status = "censored"
        else:
            status = "bitter" if rows["bitter"].any() else "untested_concentration"
        spread = chosen["log10_threshold_m"]
        pooled.append(
            {
                "peptide": peptide,
                "length": len(peptide),
                "stratum": predict.stratum(len(peptide)),
                "status": status,
                "log10_threshold_m": float(spread.mean()) if len(chosen) else None,
                "tested_up_to_log10_m": float(censored.max()) if len(censored) else None,
                "n_records": len(rows),
                "n_measurements": len(values),
                "n_independent": int(values["independent"].sum()),
                "n_sources": rows["source"].nunique(),
                "spread_log10": float(spread.max() - spread.min()) if len(chosen) > 1 else None,
                "bitter": bool(rows["bitter"].any()),
                "classification_conflict": bool(rows["bitter"].any() and (~rows["bitter"]).any()),
                "sources": " ".join(sorted(set(rows["source"]))),
                "references": " ".join(sorted(set(values["reference"]))),
                "primary_reference": _primary_reference(values, rows),
                "licence_tier": "A" if (rows["licence_tier"] == "A").any() else "B",
                "food_source": _food_vote(rows),
                "plant_source": bool(rows["plant_source"].any()),
                # True only where every source that names a food names a plant one: the strict
                # plant holdout keeps peptides a dairy study also reports on the training side.
                "plant_source_only": bool(
                    rows["plant_source"].any() and not _named_non_plant_food(rows)
                ),
            }
        )
    frame = pd.DataFrame(pooled).sort_values("peptide").reset_index(drop=True)
    frame["primary_laboratory"] = [laboratory(r) for r in frame["primary_reference"]]
    return frame


def _named_non_plant_food(rows: pd.DataFrame) -> bool:
    """Whether any record names a food that is not a plant one."""
    named = rows["food_source"] != "unspecified"
    return bool((named & ~rows["plant_source"]).any())


def _food_vote(rows: pd.DataFrame) -> str:
    """The most specific food source any source gives for a peptide."""
    named = [f for f in rows["food_source"] if f != "unspecified"]
    if not named:
        return "unspecified"
    return str(pd.Series(named).value_counts().sort_index().idxmax())


def _primary_reference(values: pd.DataFrame, rows: pd.DataFrame) -> str:
    """The one reference group a peptide belongs to: its first original measurement.

    Peptides measured by several references go to the alphabetically first of them, so the
    assignment does not depend on row order; peptides with no attributed measurement go to the
    source that lists them.
    """
    original = values[values["independent"]]
    if len(original):
        return str(sorted(original["reference"])[0])
    attributed = sorted({r for r in rows["reference"] if r and not str(r).startswith("cite:")})
    if attributed:
        return attributed[0]
    return str(sorted(rows["source"])[0])


SPREAD_COLUMNS = [
    "peptide",
    "stratum",
    "n_laboratories",
    "sd_log10",
    "range_log10",
    "laboratories",
    "values_log10",
    "references",
    "unverified",
]


def _chi_factor(degrees: int, quantile: float) -> float:
    """Scale from a pooled SD to one end of its chi-square interval."""
    return math.sqrt(degrees / stats.chi2.ppf(quantile, degrees))


def _frame(value: object) -> pd.DataFrame:
    """A frame out of a noise result, for mypy's benefit."""
    assert isinstance(value, pd.DataFrame)
    return value


def _plain(fields: dict[str, object]) -> dict[str, object]:
    """A noise result without its frames, ready for JSON."""
    return {k: v for k, v in fields.items() if not isinstance(v, pd.DataFrame)}


def by_laboratory(records: pd.DataFrame) -> pd.DataFrame:
    """One value per (peptide, laboratory) over independent measurements only."""
    values = measurements(records)
    independent = values[values["independent"]]
    return (
        independent.groupby(["peptide", "laboratory"], as_index=False)
        .agg(
            log10_threshold_m=("log10_threshold_m", "mean"),
            references=("reference", lambda s: " ".join(sorted(set(s)))),
            n_references=("reference", "nunique"),
        )
        .sort_values(["peptide", "laboratory"])
        .reset_index(drop=True)
    )


def noise(records: pd.DataFrame, *, drop_identical: bool = True) -> dict[str, object]:
    """Between-laboratory spread of log10 threshold from peptides measured by two labs or more.

    The pooled within-peptide standard deviation over peptides with a value from at least two
    laboratories, with a chi-square interval on the pooled variance. With drop_identical, a
    peptide whose laboratory values are all the same number to the digit is left out: that is a
    copy that the compilations attributed to two papers, not a repeat measurement.
    """
    labs = by_laboratory(records)
    counts = labs.groupby("peptide")["laboratory"].count()
    repeated = [p for p in counts[counts > 1].index]
    spreads = []
    copies = []
    degrees = 0
    weighted = 0.0
    for peptide in repeated:
        group = labs[labs["peptide"] == peptide]
        values = group["log10_threshold_m"]
        n = len(group)
        variance = float(values.var(ddof=1))
        cited = " ".join(sorted(group["references"]))
        row = {
            "peptide": peptide,
            "stratum": predict.stratum(len(peptide)),
            "n_laboratories": n,
            "sd_log10": math.sqrt(variance),
            "range_log10": float(values.max() - values.min()),
            "laboratories": " ".join(sorted(group["laboratory"])),
            "values_log10": "; ".join(
                f"{r.laboratory}={r.log10_threshold_m:.2f}"
                for r in group.sort_values("laboratory").itertuples()
            ),
            "references": cited,
            "unverified": "; ".join(
                note for doi, note in UNVERIFIED_REFERENCES.items() if doi in cited
            ),
        }
        if drop_identical and variance == 0.0:
            copies.append(row)
            continue
        weighted += (n - 1) * variance
        degrees += n - 1
        spreads.append(row)
    pooled_sd = math.sqrt(weighted / degrees) if degrees else float("nan")
    # Chi-square interval on a pooled variance with `degrees` degrees of freedom.
    lower = pooled_sd * _chi_factor(degrees, 0.975) if degrees else float("nan")
    upper = pooled_sd * _chi_factor(degrees, 0.025) if degrees else float("nan")
    frame = pd.DataFrame(spreads, columns=SPREAD_COLUMNS)
    return {
        "pooled_sd_log10": pooled_sd,
        "ci95_log10": [lower, upper],
        "degrees_of_freedom": degrees,
        "peptides": len(spreads),
        "independent_pairs": int(sum(n * (n - 1) // 2 for n in frame["n_laboratories"])),
        "laboratories_behind_it": (
            len(set(" ".join(frame["laboratories"]).split())) if len(frame) else 0
        ),
        "peptides_with_identical_copies": len(copies),
        "strata": frame["stratum"].value_counts().sort_index().to_dict() if len(frame) else {},
        "unverified_pairs": sorted(frame.loc[frame["unverified"] != "", "peptide"]),
        "per_peptide": frame.sort_values("sd_log10", ascending=False).reset_index(drop=True),
        "identical_copies": pd.DataFrame(copies, columns=SPREAD_COLUMNS),
    }


def _pooled_sd(frame: pd.DataFrame) -> dict[str, object]:
    """Pooled SD and its chi-square interval over a set of per-peptide spreads."""
    degrees = int((frame["n_laboratories"] - 1).sum())
    weighted = float(((frame["n_laboratories"] - 1) * frame["sd_log10"] ** 2).sum())
    pooled = math.sqrt(weighted / degrees) if degrees else float("nan")
    return {
        "pooled_sd_log10": round(pooled, 4),
        "ci95_log10": [
            round(pooled * _chi_factor(degrees, 0.975), 4) if degrees else float("nan"),
            round(pooled * _chi_factor(degrees, 0.025), 4) if degrees else float("nan"),
        ],
        "peptides": len(frame),
        "degrees_of_freedom": degrees,
    }


def noise_sensitivity(spread: dict[str, object], *, drop: int = 3) -> list[dict[str, object]]:
    """The estimate again without the most discrepant peptides, one at a time and together.

    The floor rests on few pairs, so a reader needs to see how far one peptide moves it.
    """
    frame = _frame(spread["per_peptide"])
    worst = list(frame.sort_values("sd_log10", ascending=False)["peptide"].head(drop))
    rows: list[dict[str, object]] = [{"left_out": "nothing", **_pooled_sd(frame)}]
    for peptide in worst:
        kept = frame[frame["peptide"] != peptide]
        rows.append({"left_out": peptide, **_pooled_sd(kept)})
    if worst:
        kept = frame[~frame["peptide"].isin(worst)]
        rows.append({"left_out": " ".join(worst), **_pooled_sd(kept)})
    unverified = sorted(frame.loc[frame["unverified"] != "", "peptide"])
    if unverified:
        kept = frame[~frame["peptide"].isin(unverified)]
        rows.append({"left_out": "unverified: " + " ".join(unverified), **_pooled_sd(kept)})
    return rows


def conflicts(records: pd.DataFrame, *, copy_tolerance: float = COPY_TOLERANCE) -> pd.DataFrame:
    """Unit and transcription conflicts: the same measurement copied with different values.

    Two records that name the same peptide and the same original reference describe one
    measurement, so a difference between them is a copying error, not laboratory noise. A
    difference near three log units is a milli/micro unit slip.
    """
    numeric = records[records["log10_threshold_m"].notna()]
    found = []
    for (peptide, reference), group in numeric.groupby(["peptide", "reference"]):
        if group["source"].nunique() < 2:
            continue
        spread = float(group["log10_threshold_m"].max() - group["log10_threshold_m"].min())
        if spread <= copy_tolerance:
            continue
        found.append(
            {
                "peptide": peptide,
                "reference": reference,
                "kind": (
                    "unit slip of about 1000x"
                    if abs(spread - 3.0) < 0.3
                    else "transcription difference"
                ),
                "spread_log10": spread,
                "values": "; ".join(
                    f"{row.source}={row.raw_value} ({row.log10_threshold_m:.2f})"
                    for row in group.itertuples()
                ),
            }
        )
    classes = records.groupby("peptide")["bitter"].nunique()
    for peptide in classes[classes > 1].index:
        rows = records[records["peptide"] == peptide]
        found.append(
            {
                "peptide": peptide,
                "reference": " ".join(sorted(set(rows["reference"]))),
                "kind": "bitter in one source, not bitter in another",
                "spread_log10": float("nan"),
                "values": "; ".join(
                    f"{row.source}:{'bitter' if row.bitter else 'not bitter'}"
                    for row in rows.itertuples()
                ),
            }
        )
    return pd.DataFrame(found, columns=["peptide", "reference", "kind", "spread_log10", "values"])


def cross_source_disagreement(pooled: pd.DataFrame, records: pd.DataFrame) -> pd.DataFrame:
    """How far apart the sources are for peptides that more than one source gives a number for."""
    numeric = records[records["log10_threshold_m"].notna()]
    by_source = numeric.groupby(["peptide", "source"], as_index=False)["log10_threshold_m"].mean()
    counts = by_source.groupby("peptide")["source"].count()
    shared = counts[counts > 1].index
    rows = []
    for peptide in shared:
        group = by_source[by_source["peptide"] == peptide]
        spread = float(group["log10_threshold_m"].max() - group["log10_threshold_m"].min())
        rows.append(
            {
                "peptide": peptide,
                "n_sources": len(group),
                "spread_log10": spread,
                "values": "; ".join(
                    f"{r.source}={r.log10_threshold_m:.2f}" for r in group.itertuples()
                ),
            }
        )
    columns = ["peptide", "n_sources", "spread_log10", "values"]
    return pd.DataFrame(rows, columns=columns).sort_values("spread_log10", ascending=False)


def build() -> Labels:
    """Every measurement record from every source, with the entries left out and why."""
    bps, excluded = bps_records()
    kuhfeld, kuhfeld_excluded = kuhfeld_records()
    records = pd.DataFrame(bps + xu_chung_records() + rohrl_records() + kuhfeld)
    wrong = [
        WRONG_ENTRIES.get((s, p), "")
        for s, p in zip(records["source"], records["peptide"], strict=True)
    ]
    excluded_wrong = [
        {"source": s, "entry": p, "reason": reason, "taste": "bitter" if b else "not bitter"}
        for s, p, b, reason in zip(
            records["source"], records["peptide"], records["bitter"], wrong, strict=True
        )
        if reason
    ]
    records = records[[not reason for reason in wrong]].copy()
    # A value credited to the prediction paper has no known source: it stays a label but never
    # counts as a measurement, and its record says so.
    ney = records["reference"] == NEY_1971
    numeric = records["log10_threshold_m"].notna()
    records.loc[ney & numeric, "reference"] = UNKNOWN_SOURCE
    records.loc[ney, "reference_kind"] = "compilation"
    records["length"] = records["peptide"].str.len()
    records["stratum"] = [predict.stratum(n) for n in records["length"]]
    records = records.sort_values(["peptide", "source", "record_id"]).reset_index(drop=True)
    exclusions = pd.DataFrame(excluded + kuhfeld_excluded + excluded_wrong).sort_values(
        ["source", "entry", "reason"]
    )
    schema.validate(records[[c.name for c in schema.LABELS.columns]], schema.LABELS)
    return Labels(records=records, exclusions=exclusions.reset_index(drop=True))


DIRECTORY = paths.PROCESSED / "labels"
DESIGNS = splits.DESIGNS


def free_amino_acids() -> pd.DataFrame:
    """Thresholds of free amino acids, which the objective's exopeptidase term needs.

    Single residues are not peptides and stay out of the label and modelling tables; the bitter
    load counts them in a term of their own, so their thresholds are kept here.
    """
    rows = _bps_rows()
    found = []
    for _, row in rows.iterrows():
        residue = row["amino acid sequence"].strip()
        if len(residue) != 1 or not chem.is_canonical(residue):
            continue
        threshold = _number(row["BTT [mmol/L]"])
        dois = [_doi_id(row[f"doi{i}"]) for i in range(1, 9) if row[f"doi{i}"].strip()]
        citations = re.sub(r"\s+", " ", row["References (red=not found)"]).strip()
        reference = dois[0] if dois else ""
        # BPS lists the value's own paper in a bracket where it is not the first citation:
        # arginine's 25 mmol/L is Otagiri's, not Wieser & Belitz's.
        for citation, note in _alternatives(citations):
            stated = _bitter_value(note)
            if threshold and stated and abs(stated - threshold) < 1e-9:
                identifier, _ = resolve(citation)
                reference = identifier or reference
                break
        found.append(
            {
                "residue": residue,
                "bitter": row["taste quality (1)"].strip() == "bitter",
                "log10_threshold_m": _log10_m(threshold) if threshold else None,
                "source": "bps-dump",
                "reference": reference,
                "reference_citation": citations,
                "raw_value_mmol_l": row["BTT [mmol/L]"].strip(),
            }
        )
    frame = pd.DataFrame(found).drop_duplicates(subset=["residue", "log10_threshold_m"])
    return frame.sort_values("residue").reset_index(drop=True)


def residues_without_a_threshold(table: pd.DataFrame) -> list[str]:
    """Proteinogenic amino acids with no threshold on record."""
    known = set(table.loc[table["log10_threshold_m"].notna(), "residue"])
    return sorted(set(chem.AMINO_ACIDS) - known)


def write_tables(
    records: pd.DataFrame,
    pooled: pd.DataFrame,
    folds: pd.DataFrame,
    amino_acids: pd.DataFrame,
) -> dict[str, str]:
    """Write the derived tables and return the SHA-256 of each, so drift is detectable."""
    DIRECTORY.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, frame in (
        ("records", records),
        ("pooled", pooled),
        ("folds", folds),
        ("free_amino_acids", amino_acids),
    ):
        path = DIRECTORY / f"{name}.csv"
        frame.to_csv(path, index=False, lineterminator="\n")
        digests[str(path.relative_to(paths.ROOT))] = registry.sha256_of(path)
    return digests


def counts(records: pd.DataFrame, pooled: pd.DataFrame) -> dict[str, Any]:
    """Every headline count the run summary reports."""
    numeric = pooled[pooled["status"] == "threshold"]
    is_bps = (records["source"] == "bps-dump") & records["log10_threshold_m"].notna()
    bps_numeric = records[is_bps]
    censored = pooled[pooled["status"] == "censored"]
    not_bitter = pooled[pooled["status"].isin(["censored", "untested_concentration"])]
    bands = ["2-5 residues", "6-10 residues", "11+ residues"]
    lengths = pd.cut(numeric["length"], [1, 5, 10, 10_000], labels=bands)
    return {
        "records": len(records),
        "peptides": len(pooled),
        "records_by_source": records.groupby("source").size().to_dict(),
        "records_by_value_kind": records.groupby("value_kind").size().to_dict(),
        "peptides_by_status": pooled.groupby("status").size().to_dict(),
        "peptides_with_threshold": len(numeric),
        "peptides_with_threshold_by_stratum": numeric.groupby("stratum").size().to_dict(),
        "peptides_with_threshold_by_length_band": lengths.value_counts().sort_index().to_dict(),
        "peptides_by_licence_tier": pooled.groupby("licence_tier").size().to_dict(),
        "peptides_by_food_source": pooled.groupby("food_source").size().to_dict(),
        "peptides_with_threshold_by_food_source": numeric.groupby("food_source").size().to_dict(),
        "plant_peptides": int(pooled["plant_source"].sum()),
        "plant_peptides_with_threshold": int(numeric["plant_source"].sum()),
        "plant_only_peptides_with_threshold": int(numeric["plant_source_only"].sum()),
        "not_bitter_peptides": len(not_bitter),
        "not_bitter_with_a_tested_concentration": len(censored),
        "not_bitter_without_a_tested_concentration": int(len(not_bitter) - len(censored)),
        "not_bitter_records": int((~records["bitter"]).sum()),
        "not_bitter_records_with_a_tested_concentration": int(
            records["tested_up_to_log10_m"].notna().sum()
        ),
        "bitter_without_threshold": int((pooled["status"] == "bitter").sum()),
        "peptides_in_more_than_one_source": int((pooled["n_sources"] > 1).sum()),
        "original_references": int(
            records.loc[records["reference_kind"] == "original", "reference"].nunique()
        ),
        "reference_groups": int(pooled["primary_reference"].nunique()),
        "reference_groups_over_labelled_peptides": int(numeric["primary_reference"].nunique()),
        "classification_conflicts": int(pooled["classification_conflict"].sum()),
        "bps_peptides_with_threshold": int(bps_numeric["peptide"].nunique()),
        "tier_a_peptides": int((pooled["licence_tier"] == "A").sum()),
        # Values BPS credits to the Ney 1971 prediction paper: labels with no known source.
        "peptides_whose_value_has_no_known_source": sorted(
            set(records.loc[records["reference"] == UNKNOWN_SOURCE, "peptide"])
        ),
        # Cheese-table ranges printing fewer numbers than they cite papers: no numeric label.
        "ranges_left_without_a_numeric_label": sorted(
            f"{row.peptide} {row.raw_value}"
            for row in records[
                records["value_kind"] == "range across papers, unattributable"
            ].itertuples()
        ),
    }


def run() -> Path:
    """Build the label table, the modelling table and the splits; write a committed summary."""
    built = build()
    records = built.records
    pooled = pool(records)
    folds = splits.assign(pooled)
    per_reference = measurements(records)
    spread = noise(records)
    spread_with_identical_kept = noise(records, drop_identical=False)
    cross_source = cross_source_disagreement(pooled, records)
    floor, floor_ci = spread["pooled_sd_log10"], spread["ci95_log10"]
    assert isinstance(floor, float) and isinstance(floor_ci, list)

    config = {
        "sources": {name: LICENCE_TIER[name] for name in ("bps-dump", *CURATED_SOURCES)},
        "pooling_rule": (
            "one row per peptide; one value per original reference (copies of a reference "
            "averaged), then the mean over independent references; a peptide with no attributed "
            "original measurement keeps the mean of what the compilations state"
        ),
        "censoring_rule": (
            "a non-bitter record is right-censored only where the source states a concentration "
            "tasted ('>x' or 'no or >x'), read as the number after '>'; a plain number on a "
            "non-bitter row is that paper's threshold for another taste quality and is not used "
            "as a censoring concentration; a peptide any source reports bitter is never censored"
        ),
        "range_rule": (
            "the cheese table's ranges span sources and are not ordered low to high, so they are "
            "never averaged across papers: in table 2.5, whose ranges are known to run in the "
            "order of their cited papers, a range printing one number per cited paper gives each "
            "number to its paper as its own record; a range from one paper is summarised by the "
            "geometric mean of its ends; any other range leaves the row without a numeric label, "
            "unless that laboratory's own value is known from its paper"
        ),
        "dropped_values": {f"{p} {v}": reason for (p, v), reason in BAD_VALUES.items()},
        "wrong_entries": {f"{s}:{p}": reason for (s, p), reason in WRONG_ENTRIES.items()},
        # Supervisor decisions of 2026-12-15 on the Phase 2 label foundation.
        "likelihood_rule": (
            "the regression likelihood takes the peptides with a numeric threshold plus the "
            "right-censored peptides that state a tested concentration; peptides not bitter "
            "with no concentration on record stay out of it as an unused class and remain "
            "available to the bitter / not-bitter classification task; no bound is imputed"
        ),
        "gate2_rule": (
            "out-of-fold predictions are pooled over all folds within a length stratum and the "
            "bootstrap resamples reference groups, so the minimum of "
            f"{splits.MIN_HELD_OUT} peptides applies to the pooled count per stratum, not to a "
            "single fold"
        ),
        "primary_design": "leave_study_out",
        "sensitivity_designs": ["leave_laboratory_out", "kmer", "plant_holdout_strict"],
        "laboratory_rule": (
            "leave_laboratory_out sends a peptide to the laboratory behind its primary "
            "reference, which is the alphabetically first of its original references, so a "
            "peptide several laboratories measured sits in exactly one fold"
        ),
        "plant_holdout_rule": (
            "plant_holdout holds out every peptide a source attributes to a plant food; "
            "plant_holdout_strict drops those another food also claims and carries no stratum "
            "statement, only one pooled number"
        ),
        "leakage_flag_rule": (
            "leak_<design> marks a peptide that shares a 4-residue stretch, or its unordered "
            "composition below four residues, with a peptide in another fold of that design"
        ),
        "free_amino_acids": (
            "single residues are not peptides: they are written to free_amino_acids.csv for the "
            "objective's exopeptidase term and kept out of the peptide modelling table"
        ),
        # The floor is the between-laboratory SD this run computes, so it follows the data.
        "noise_floor_log10": round(floor, 3),
        "noise_floor_ci95_log10": [round(float(end), 3) for end in floor_ci],
        "noise_floor_limit": "no independent repeat exists above three residues",
        "compilations_not_counted_as_measurements": list(COMPILATIONS),
        "designs": list(DESIGNS),
        "kmer": splits.KMER,
        "identity_threshold": splits.IDENTITY,
        "gate2_minimum_pooled_peptides": splits.MIN_HELD_OUT,
    }
    record = runs.start_run("phase2/labels", config, seed=0)
    record.use(*BPS)
    for name in CURATED_SOURCES:
        record.use(name, "thresholds.csv")
    amino_acids = free_amino_acids()
    digests = write_tables(records, pooled, folds, amino_acids)

    out = record.directory
    amino_acids.to_csv(out / "free_amino_acids.csv", index=False)
    splits.leakage_shares(folds).to_csv(out / "leakage_shares.csv", index=False)
    built.exclusions.to_csv(out / "exclusions.csv", index=False)
    _frame(spread["per_peptide"]).to_csv(out / "noise_per_peptide.csv", index=False)
    _frame(spread["identical_copies"]).to_csv(out / "noise_identical_copies.csv", index=False)
    conflicts(records).to_csv(out / "conflicts.csv", index=False)
    cross_source.to_csv(out / "cross_source_disagreement.csv", index=False)
    sizes = pd.concat(
        [
            splits.fold_sizes(folds, design).assign(design=design).rename_axis("fold").reset_index()
            for design in DESIGNS
        ]
    )
    sizes.to_csv(out / "fold_sizes.csv", index=False)

    summary = {
        "counts": counts(records, pooled),
        "exclusions": built.exclusions.groupby("reason").size().to_dict(),
        "noise": {
            "between_laboratory": _plain(spread),
            "sensitivity_leaving_peptides_out": noise_sensitivity(spread),
            "every_repeat_is_a_di_or_tripeptide": bool(
                all(len(p) <= 3 for p in _frame(spread["per_peptide"])["peptide"])
            ),
            "sensitivity_identical_values_kept": _plain(spread_with_identical_kept),
        },
        "measurements": {
            "peptide_reference_pairs": len(per_reference),
            "independent_pairs": int(per_reference["independent"].sum()),
            "pairs_copied_by_more_than_one_source": int((per_reference["n_sources"] > 1).sum()),
            "pairs_whose_copies_disagree_and_were_resolved_to_tier_a": int(
                per_reference["superseded_copies"].sum()
            ),
            "laboratories": int(
                per_reference.loc[per_reference["independent"], "laboratory"].nunique()
            ),
        },
        "cross_source_disagreement": {
            "peptides_with_a_number_from_more_than_one_source": len(cross_source),
            "over_half_a_log": int((cross_source["spread_log10"] > 0.5).sum()),
            "over_one_log": int((cross_source["spread_log10"] > 1.0).sum()),
        },
        "splits": {
            design: splits.summary(folds, design, holdout=splits.HOLDOUT_FOLD.get(design))
            for design in DESIGNS
        },
        "leakage": splits.leakage_shares(folds).to_dict(orient="records"),
        "identity_clustering": identity_report(folds),
        "free_amino_acids": {
            "residues_with_a_threshold": int(amino_acids["log10_threshold_m"].notna().sum()),
            "rows": len(amino_acids),
            "proteinogenic_residues_without_a_threshold": residues_without_a_threshold(amino_acids),
        },
        "likelihood_rows": {
            "numeric_thresholds": int((pooled["status"] == "threshold").sum()),
            "right_censored": int((pooled["status"] == "censored").sum()),
            "unused_not_bitter_class": int((pooled["status"] == "untested_concentration").sum()),
            "bitter_without_a_number": int((pooled["status"] == "bitter").sum()),
        },
        "tables": digests,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    record.write_record()
    _report(summary, out)
    return out


def identity_report(folds: pd.DataFrame) -> dict[str, Any]:
    """Near-duplicate structure at 80% identity, which never defines a fold."""
    out = {}
    for name, rows in (("labelled", folds[folds["status"] == "threshold"]), ("all", folds)):
        sizes = rows["identity_cluster"].value_counts()
        out[name] = {
            "peptides": len(rows),
            "clusters": len(sizes),
            "singletons": int((sizes == 1).sum()),
            "singleton_share": round(float((sizes == 1).mean()), 4),
            "largest_cluster": int(sizes.max()) if len(sizes) else 0,
        }
    return out


def table_digests() -> dict[str, str]:
    """SHA-256 of the built tables as they stand on disk."""
    return {
        str(path.relative_to(paths.ROOT)): registry.sha256_of(path)
        for path in sorted(DIRECTORY.glob("*.csv"))
        if path.is_file()
    }


def content_digest(frame: pd.DataFrame) -> str:
    hashed = pd.util.hash_pandas_object(frame, index=False).to_numpy().tobytes()
    return hashlib.sha256(",".join(map(str, frame.columns)).encode() + hashed).hexdigest()


def _report(summary: dict[str, Any], out: Path) -> None:
    head = summary["counts"]
    print(
        f"labels: {head['records']} records over {head['peptides']} peptides; "
        f"{head['peptides_with_threshold']} with a numeric threshold "
        f"({head['peptides_with_threshold_by_length_band']}), "
        f"{head['not_bitter_peptides']} tested and not bitter "
        f"({head['not_bitter_with_a_tested_concentration']} with a stated concentration), "
        f"{head['bitter_without_threshold']} bitter without a number"
    )
    print(f"  sources: {head['records_by_source']}; tiers: {head['peptides_by_licence_tier']}")
    print(
        f"  references: {head['original_references']} original, {head['reference_groups']} groups"
    )
    spread = summary["noise"]["between_laboratory"]
    print(
        f"  between-laboratory SD {spread['pooled_sd_log10']:.3f} log10 "
        f"[{spread['ci95_log10'][0]:.3f}, {spread['ci95_log10'][1]:.3f}] from "
        f"{spread['peptides']} peptides, {spread['independent_pairs']} independent pairs, "
        f"{spread['laboratories_behind_it']} laboratories"
    )
    for design, fields in summary["splits"].items():
        gate = fields["gate2"]
        print(
            f"  {design:21s} {fields['folds']:4d} folds, largest {fields['largest_fold']:4d}, "
            f"pooled out of fold {gate['pooled_out_of_fold_by_stratum']}, "
            f"below {gate['minimum']}: {gate['strata_below_gate_minimum']}"
        )
        if "held_out_peptides" in fields:
            print(
                f"    held out {fields['held_out_peptides']} peptides "
                f"{fields['held_out_by_stratum']}, pooled only, no stratum statement"
            )
    for row in summary["leakage"]:
        print(f"  leakage {row['design']:21s} {row['flagged']:4d} of {row['peptides']} flagged")
    amino = summary["free_amino_acids"]
    print(
        f"  free amino acids: {amino['residues_with_a_threshold']} with a threshold, "
        f"no threshold on record for {amino['proteinogenic_residues_without_a_threshold']}"
    )
    print(f"-> {out}")
