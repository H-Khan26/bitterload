"""Bonds and residues per gram of each substrate, the two denominators a reported DH can use.

A DH from a bond-counting assay (OPA, TNBS, pH-stat against a tabulated h_tot) divides by peptide
bonds per gram. A DH from free alpha-amino nitrogen against the same material after complete acid
hydrolysis divides by residues per gram (one alpha-amino group per residue) unless the untreated
substrate's own amino groups are subtracted, as in PXD034139 (AN_tot - AN_0): that leaves one
fewer per chain, which is bonds per gram again. This prints both for every substrate config, with
the mass shares each config fixes, so the Phase 3 configs can state the right number.

    uv run python analysis/phase3/substrate_h_tot.py
"""

from bitterload import mixture, substrate

print(f"{'substrate':20s} {'chains':>6s} {'bonds/g':>9s} {'residues/g':>11s} {'ratio':>7s} shares")
for name in substrate.names():
    chains = substrate.build(name)
    configured = substrate.mass_shares(name)
    shares = mixture.normalised(configured or mixture.equal_shares(chains), chains)
    bonds = mixture.h_tot_mmol_per_g(chains, shares)
    umol = mixture.chain_umol_per_g(chains, shares)
    residues = bonds + sum(umol.values()) / 1000.0
    print(
        f"{name:20s} {len(chains):6d} {bonds:9.3f} {residues:11.3f} {residues / bonds:7.4f} "
        f"{'config' if configured else 'equal per parent protein'}"
    )
