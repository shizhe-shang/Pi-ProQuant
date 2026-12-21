"""Score published protein summaries against the PXD001819 spike-in doses."""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wrproteo", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.wrproteo
    data = root / "inst/extdata"
    ups_code = (root / "R/getUPS1acc.R").read_text()
    accessions = set(re.findall(r'"([A-Z0-9]+)(?:-[0-9]+)?"',
                                ups_code.split("acFull=c(", 1)[1].split("),", 1)[0]))
    if len(accessions) != 48:
        raise ValueError("expected the published 48-protein UPS1 list")
    # The current and historical ubiquitin identifiers are both supported.
    accessions.add("P62988")
    mq = pd.read_csv(data / "proteinGroups.txt.gz", sep="\t", low_memory=False)
    mq = mq.loc[mq["Reverse"].ne("+") & mq["Potential contaminant"].ne("+")].set_index("Majority protein IDs")
    mq = mq.loc[~mq.index.duplicated(keep=False)]
    proline = pd.read_excel(data / "pxd001819_PL.xlsx", sheet_name="Protein sets").set_index("accession")
    proline.index = proline.index.str.extract(r"^[^|]+\|([^|]+)\|", expand=False)
    proline = proline.loc[~proline.index.duplicated(keep=False)]
    settings = pd.read_excel(data / "pxd001819_PL.xlsx", sheet_name="Search settings and infos", header=None)
    channels = settings.set_index(0).loc[["quant_channel_name", "result_set_name"]].T.dropna()
    raw_re = r"UPS1_(\d+)amol_R(\d+)"
    proline_map = {f"abundance_{row.quant_channel_name}": re.search(raw_re, row.result_set_name).groups()
                   for row in channels.itertuples()}
    rows = []
    for name, table, column_map in [
        ("MaxQuant LFQ", mq, {c: re.fullmatch(r"LFQ intensity (\d+)amol_(\d+)", c).groups()
                              for c in mq if re.fullmatch(r"LFQ intensity (\d+)amol_(\d+)", c)}),
        ("Proline", proline, proline_map),
    ]:
        values = table.loc[table.index.isin(accessions), list(column_map)].apply(pd.to_numeric, errors="coerce")
        values.columns = pd.MultiIndex.from_tuples([(int(d), int(r)) for d, r in column_map.values()])
        if values.shape[1] != 27 or not values.columns.is_unique:
            raise ValueError(f"{name}: expected nine doses with three replicates")
        values = np.log2(values.where(values > 0))
        n_per_dose = values.T.groupby(level=0).count().T
        means = values.T.groupby(level=0).mean().T.where(n_per_dose >= 2)
        for dose in means:
            if dose == 12500:
                continue
            observed = (means[dose] - means[12500]).dropna()
            truth = np.log2(dose / 12500)
            error = observed - truth
            rows.append((name, dose, truth, len(observed), error.median(), error.abs().median()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows, columns=["summary", "dose_amol", "expected_log2fc", "matched_proteins",
                                "median_bias", "median_absolute_error"]
                 ).to_csv(args.output, sep="\t", index=False)


if __name__ == "__main__":
    main()
