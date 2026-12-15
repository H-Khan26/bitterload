"""Rerun the consistency checks of the peptide release tables from the committed CSVs.

    uv run python analysis/phase3/consistency.py

For every dataset in thesis.DATASETS: contract and cross-table problems; quantified values above
the injected parent concentration; mean and max summed concentration over residues per sample
against that concentration; peptides whose concentration falls and then rises by more than 50 %
within one replicate run (series ordered by DH, else by time).
"""

from __future__ import annotations

import pandas as pd

from bitterload import thesis


def residue_profile(group: pd.DataFrame, length: int) -> tuple[float, float]:
    totals = [0.0] * length
    columns = (group["start"], group["end"], group["concentration_um"])
    for start, end, value in zip(*columns, strict=True):
        for i in range(int(start) - 1, min(int(end), length)):
            totals[i] += float(value)
    return sum(totals) / length, max(totals)


def main() -> None:
    for name in thesis.DATASETS:
        print(f"\n==== {name}")
        problems = thesis.problems(name)
        print(f"contract problems: {problems or 'none'}")
        conditions = thesis.load(name, "conditions")
        peptides = thesis.load(name, "peptides")
        proteins = thesis.load(name, "proteins")
        lengths = {
            p: len(s)
            for p, s, d in proteins[["protein", "sequence", "default_variant"]].values
            if d
        }
        values = peptides[peptides["status"] == "quantified"].merge(conditions, on="sample_id")
        c0 = pd.to_numeric(values["injected_c0_um"])
        above = values[values["concentration_um"] > c0]
        print(f"quantified values {len(values)}, above injected C0: {len(above)}")
        for row in above.sort_values("concentration_um", ascending=False).head(10).itertuples():
            print(
                f"  {row.sample_id} {row.label}: {row.concentration_um:.1f} > {row.injected_c0_um}"
            )

        print("samples whose summed residue concentration exceeds C0 by more than 15 % (mean):")
        for (sample, protein), group in values.groupby(["sample_id", "protein"]):
            mean, top = residue_profile(group, lengths[protein])
            c0_sample = pd.to_numeric(group["injected_c0_um"]).iloc[0]
            if pd.isna(c0_sample) or mean > 1.15 * c0_sample:
                print(f"  {sample} {protein}: mean {mean:.1f}, max {top:.1f}, C0 {c0_sample}")

        order = conditions.assign(
            point=conditions["dh_percent"].fillna(conditions["time_s"])
        ).set_index("sample_id")
        series = peptides.join(order[["series_id", "replicate", "point"]], on="sample_id")
        series["value"] = series["concentration_um"].fillna(0.0)
        rebounds = 0
        keys = ["series_id", "replicate", "protein", "label"]
        for key, group in series.sort_values("point").groupby(keys):
            run = group["value"].tolist()
            # A dip: a point well below an earlier peak and well below a later value.
            dips = [
                j
                for j in range(1, len(run) - 1)
                if max(run[:j]) >= 1.0
                and run[j] < 0.67 * max(run[:j])
                and max(run[j + 1 :]) > 1.5 * max(run[j], 0.5)
            ]
            if dips:
                rebounds += 1
                if rebounds <= 10:
                    print(f"  falls then rises: {' '.join(map(str, key))}: {run}")
        print(f"peptides that fall then rise by more than 50 %: {rebounds}")


if __name__ == "__main__":
    main()
