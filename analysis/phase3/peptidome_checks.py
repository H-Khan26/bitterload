"""Verification of the measured potato peptidome: the sample mapping, the flanks, the floor.

Seven checks, each printed with the number it is compared against:

1. Sample mapping. The peptide count and the intensity-weighted mean length (PCLavg) of every
   sample must reproduce Table 4 of Gregersen Echers et al. 2023. Nothing in the pipeline is
   fitted to those numbers, so agreement confirms which Intensity column is which hydrolysate.
2. Match between runs. The same counts over MS/MS rows alone, which must fall short of Table 4:
   the paper's counts include peptides whose intensity was transferred from another run, which is
   why the table keeps them and every count-based statistic is reported for both row scopes.
3. Flanking residues. For the peptides whose leading protein is in the potato substrate, the
   peptide and the four flanking residues are re-derived from the UniProt precursor sequence and
   compared with what MaxQuant reports.
4. The detectable floor. The length histogram around the floor, against the search settings:
   the unspecific search allowed three residues, but MaxQuant's minimum peptide length of seven
   applies on top, so the floor is a search setting, not a property of the measurement.
5. Processing sites. The mature termini the substrate's UniProt features imply, how many peptide
   ends sit on one, and what the enzyme-cut statistics therefore drop.
6. Ends against sites. How many peptide ends share one cut site, the factor by which an end-based
   count overstates the number of observed cuts.
7. What the filter removes. A simulated digest of the same substrate at the same DH, before and
   after peptidome.filter_detectable, in peptides and in abundance.

    uv run python analysis/phase3/peptidome_checks.py
"""

import pandas as pd

from bitterload import digest, enzymes, mixture, peptidome, ruledigest, substrate

NAME = "pxd034139"
# Table 4 of the paper: peptide IDs and intensity-weighted average peptide length per hydrolysate.
TABLE_4 = {
    "Alcalase_01": (13140, 15.9),
    "Alcalase_1": (14106, 15.3),
    "Alcalase_3": (13125, 14.9),
    "Flavorzyme_01": (14622, 15.8),
    "Flavorzyme_1": (12936, 14.8),
    "Flavorzyme_3": (13094, 14.5),
    "Neutrase_01": (12210, 14.2),
    "Neutrase_1": (11944, 13.2),
    "Neutrase_3": (10829, 12.7),
    "Trypsin_01": (14948, 15.9),
    "Trypsin_1": (12756, 15.8),
    "Trypsin_3": (12475, 15.0),
}
SIMULATED = ("trypsin", "Trypsin_3")  # the sample a simulated digest is compared against

frame = peptidome.read(NAME)
config = peptidome.load_config(NAME)
limits = peptidome.detectable(config)

print("1. sample mapping against Table 4")
print(f"{'sample':14s} {'peptides':>9s} {'paper':>6s} {'PCLavg':>7s} {'paper':>6s}")
for sample, group in frame.groupby("sample", sort=False):
    peptides = len(group)
    pcl = (group["length"] * group["intensity_share"]).sum()
    paper_peptides, paper_pcl = TABLE_4[sample]
    flag = "" if peptides == paper_peptides and abs(pcl - paper_pcl) <= 0.05 else "  MISMATCH"
    print(f"{sample:14s} {peptides:9d} {paper_peptides:6d} {pcl:7.2f} {paper_pcl:6.1f}{flag}")

print("\n2. the same counts over MS/MS rows alone")
msms = peptidome.scoped(frame, "MS/MS rows", "all proteins")
print(f"{'sample':14s} {'MS/MS':>9s} {'matched':>8s} {'paper':>6s} {'matched intensity':>18s}")
for sample, group in frame.groupby("sample", sort=False):
    own = group[group["identification_type"] == peptidome.MSMS]
    matched = group[group["identification_type"] != peptidome.MSMS]
    paper_peptides, _ = TABLE_4[sample]
    flag = "" if len(own) < paper_peptides == len(group) else "  UNEXPECTED"
    print(
        f"{sample:14s} {len(own):9d} {len(matched):8d} {paper_peptides:6d} "
        f"{matched['intensity_share'].sum():18.3f}{flag}"
    )

print("\n3. flanking residues re-derived from the UniProt precursors")
sequences = {}
for name in ("potato",):
    for protein in substrate.load_config(name)["proteins"]:
        entry = substrate.fetch_entry(protein["accession"])
        sequences[protein["accession"]] = entry["sequence"]["value"]
rows = frame[frame["leading_protein"].isin(sequences)].drop_duplicates("peptide")
mismatched = {"peptide": 0, "n_term_p1": 0, "c_term_p1_prime": 0}
for row in rows.itertuples():
    sequence = sequences[row.leading_protein]
    if sequence[row.start - 1 : row.end] != row.peptide:
        mismatched["peptide"] += 1
        continue
    before = sequence[row.start - 2] if row.start > 1 else ""
    after = sequence[row.end] if row.end < len(sequence) else ""
    mismatched["n_term_p1"] += before != row.n_term_p1
    mismatched["c_term_p1_prime"] += after != row.c_term_p1_prime
print(f"{len(rows)} peptides on {len(sequences)} substrate proteins; disagreements {mismatched}")

print("\n4. the detectable floor")
search = config["search"]
counts = frame.drop_duplicates("peptide")["length"].value_counts().sort_index()
print(
    f"unspecific search {search['min_length']}-{search['max_length']} residues; minimum peptide "
    f"length {search['min_peptide_length']}, maximum peptide mass "
    f"{search['max_peptide_mass_da']} Da"
)
histogram = ", ".join(f"{n}:{counts.get(n, 0)}" for n in range(5, 13))
print(f"identified peptides by length: {histogram}")
print(f"committed detectable range: {limits}")

print("\n5. processing sites of the substrate's proteins")
sites = peptidome.processing_sites(config["substrate"])
print(
    f"{len(sites.accessions)} proteins; {sum(len(p) for p in sites.starts.values())} mature "
    f"N-termini, {sum(len(p) for p in sites.ends.values())} mature C-termini"
)
for terminus in ("n_term", "c_term"):
    on_site = frame[f"{terminus}_is_processing_site"]
    protein_end = frame[f"{terminus}_is_protein_terminus"]
    print(
        f"{terminus}: {int(on_site.sum())} rows on a processing site "
        f"({frame.loc[on_site, 'intensity_share'].sum() / 12:.3%} of mean sample intensity), "
        f"{int(protein_end.sum())} on a protein terminus "
        f"({frame.loc[protein_end, 'intensity_share'].sum() / 12:.3%})"
    )

print("\n6. peptide ends against distinct cut sites")
for terminus in ("n_term", "c_term"):
    cuts = peptidome.enzyme_cuts(frame, terminus)
    sites_table = peptidome.cut_sites(cuts)
    print(
        f"{terminus}: {len(cuts)} enzyme-cut ends over {len(sites_table)} (sample, site) pairs, "
        f"{len(cuts) / len(sites_table):.2f} ends per site"
    )

print("\n7. what filter_detectable removes from a simulated digest")
enzyme, sample = SIMULATED
row = next(entry for entry in peptidome.samples(config) if entry.sample == sample)
chains = substrate.build(config["substrate"])
shares = mixture.normalised(substrate.mass_shares(config["substrate"]), chains)
spec = digest.DigestSpec(
    substrate=config["substrate"],
    enzyme=enzyme,
    dh_percent=row.dh_percent,
    h_tot_reported=config["dh"]["h_tot_mmol_per_g"],
)
simulated = ruledigest.RuleDigester(shares).run(spec, chains, enzymes.load()[enzyme]).peptidome
kept = peptidome.filter_detectable(simulated, limits)
total = simulated["umol_per_g_protein"].sum()
print(
    f"{config['substrate']} + {enzyme} at DH {row.dh_percent}% (h_tot "
    f"{spec.h_tot_reported}): {len(simulated)} peptides, {len(kept)} detectable "
    f"({len(kept) / len(simulated):.1%}), abundance kept "
    f"{kept['umol_per_g_protein'].sum() / total:.1%}"
)
lengths = pd.Series(kept["peptide"].str.len())
weights = kept["umol_per_g_protein"] / kept["umol_per_g_protein"].sum()
measured = frame[frame["sample"] == sample]
print(
    f"simulated detectable mean length {lengths.mean():.2f}, abundance-weighted "
    f"{(lengths * weights).sum():.2f}; measured {measured['length'].mean():.2f} and "
    f"{(measured['length'] * measured['intensity_share']).sum():.2f}"
)
