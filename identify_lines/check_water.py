"""Count laboratory H2O positions and check state labels for the proposed pilot."""

import bz2
import csv
import sys
from collections import defaultdict
from zipfile import ZipFile


def assignments():
    """Map W2024 (v1, v2, v3, J, Ka, Kc) labels to matching POKAZATEL states."""
    with ZipFile("data/W2024.zip") as archive:
        with archive.open("W2024/W2024_energy_levels.txt") as levels:
            index = defaultdict(list)
            for line in levels:
                fields = line.split()
                if fields and not fields[0].startswith(b"%") and int(fields[-1]) > 0:
                    index[int(fields[-1])].append(tuple(fields[:6]))

    matched = set()
    with bz2.open("data/1H2-16O__POKAZATEL.states.bz2") as states:
        for line in states:
            fields = line.split()
            labels = index.get(int(fields[0]))
            if not labels or len(labels) != 1:
                continue
            # The pinned ExoMol file has a lifetime column before Ka, Kc.
            if labels[0] == tuple(fields[8:11] + fields[3:4] + fields[6:8]):
                matched.add(labels[0])
    repeated = [key for key, labels in index.items() if len(labels) > 1]
    print(f"Repeated indices: {repeated}. Unique label matches: {len(matched)}.", file=sys.stderr)
    return matched


def main():
    matched = assignments()
    with ZipFile("data/W2024.zip") as archive:
        with archive.open("W2024/W2024_transitions.txt") as lines:
            lab = [line.split() for line in lines if b"18RuFoScJo." in line]

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["rest_um", "center_cm-1", "distinct_positions", "assignments",
                     "both_labels_match"])
    for rest in (1.50227, 1.52085, 1.52595):
        window = [r for r in lab if float(r[0]) > 0
                  and abs(1e4 / float(r[0]) / rest - 1) * 299792.458 <= 50]
        positions = {float(r[0]) for r in window}
        count = sum(tuple(r[3:9]) in matched and tuple(r[9:15]) in matched for r in window)
        writer.writerow([f"{rest:.5f}", f"{1e4 / rest:.5f}", len(positions), len(window), count])


if __name__ == "__main__":
    main()
