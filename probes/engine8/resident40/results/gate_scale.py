"""门控发射时机与 W2 系数、激活通知之间的配对差。"""
from pathlib import Path
from flat_pairs import paired
from breadth import FIELDS
from crossover import BUILDS, SEEDS, validate_frame
from verify import table, require


MATRIX = ((2397, 2505, 2507, 2508), (2452, 2594, 2595, 2596), (2453, 2597, 2598, 2599))
ORDER = [*BUILDS[:12], 2316, 2397, 2452, 2453, 2505, 2507, 2508, 2588, *range(2594, 2600)]


def rows(folder):
    data = []
    for i, seed in enumerate(SEEDS, 2600):
        sample = table(folder, f"quick-{i}.csv", FIELDS, ("steady", "mixed"))
        data.extend(validate_frame(sample, i, seed, ORDER).values())
    require(len(data) == 16, "缺少题型")
    return data


def interactions(data):
    ref = MATRIX[0]
    for row in MATRIX[1:]:
        for col in range(1, 4):
            b = row[col]
            combined = paired(data, ref[0], b)
            alone = paired(data, ref[0], row[0])
            rest = paired(data, ref[0], ref[col])
            yield (row[0], ref[col], b, *combined,
                   *(round(combined[k]-alone[k]-rest[k], 3) for k in (0, 1)))


if __name__ == "__main__":
    import csv
    import sys
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("gate w2 both mean_us p95_us mean_wins p95_wins extra_us extra_p95_us".split())
    writer.writerows(interactions(rows(Path(__file__).resolve().parent)))
