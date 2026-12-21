"""Audit differential calls by gene and isoform with exact binomial intervals."""
import argparse
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", help="label=path/to/differential_results.tsv")
    args = parser.parse_args()
    rows = []
    for arg in args.inputs:
        label, path = arg.split("=", 1)
        data = pd.read_csv(path, sep="\t")
        data["changed"] = data.dtheta_true.abs() > 1e-9
        data["actual_large"] = data.dtheta_true.abs() >= 0.25 - 1e-9
        for unit, table in [
            ("isoform", data),
            ("gene", data.groupby(["gene", "delta_level"], as_index=False)[
                ["called", "changed", "actual_large"]].max()),
        ]:
            groups = [(str(level), subset, "changed") for level, subset in table.groupby("delta_level")]
            groups += [("assigned_ge_0.25", table.loc[table.delta_level >= .25], "changed"),
                       ("actual_ge_0.25", table, "actual_large")]
            for effect, subset, col in groups:
                cases = subset.loc[~subset.changed] if effect == "0.0" else subset.loc[subset[col]]
                n = len(cases)
                if n:
                    calls = int(cases.called.sum())
                    ci = binomtest(calls, n).proportion_ci()
                    rows.append((label, unit, effect, "FPR" if effect == "0.0" else "TPR",
                                 calls, n, calls / n, ci.low, ci.high))
    pd.DataFrame(rows, columns=["reference", "unit", "effect", "metric", "calls", "eligible",
                                "rate", "exact_ci95_low", "exact_ci95_high"]
                 ).to_csv(args.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
