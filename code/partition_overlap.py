"""Overlap of the auxiliary training and validation partitions across subset sizes.

The auxiliary subsets of each source are the first N images (N = 500, 2,000,
5,000) of one seeded permutation, and the first 15% of each subset forms its
validation partition. For each source and each pair of subset sizes, this script
counts how many training and validation images of the smaller subset are training
images, validation images or absent in the larger subset.

Usage:
    python partition_overlap.py DATA_DIR RESULTS_DIR

DATA_DIR holds camera_trap_membership.csv and gbif_membership.csv (data/ in the
repository). Writes auxiliary_partition_overlap.csv to RESULTS_DIR.
"""
import sys
from pathlib import Path

import pandas as pd

SIZES = ["N500", "N2000", "N5000"]
SOURCES = {"camera_trap": "camera_trap_membership.csv", "gbif": "gbif_membership.csv"}


def overlap(membership):
    rows = []
    for i, smaller in enumerate(SIZES):
        for larger in SIZES[i + 1:]:
            for part in ("train", "val"):
                selected = membership[smaller] == part
                rows.append(dict(smaller_subset=smaller, partition=part, larger_subset=larger,
                                 n_images=int(selected.sum()),
                                 train_in_larger=int((selected & (membership[larger] == "train")).sum()),
                                 val_in_larger=int((selected & (membership[larger] == "val")).sum()),
                                 absent_from_larger=int((selected & membership[larger].isna()).sum())))
    return rows


def main(data, out):
    table = []
    for source, name in SOURCES.items():
        for row in overlap(pd.read_csv(data / name)):
            table.append(dict(source=source, **row))
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(table).to_csv(out / "auxiliary_partition_overlap.csv", index=False)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
