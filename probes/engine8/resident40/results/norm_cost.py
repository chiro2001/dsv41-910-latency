"""Validate estimates for the six lanes that normalize and quantize against gate timing."""
from pathlib import Path
from statistics import mean

from gate_timing import FLAGS, FRONT, INSIDE, records
from verify import require, table

FIELDS = ("second_phase_us norm_fraction cube_fraction max_gain_us "
          "quarter_us half_us one_us behind_us")


def verify(folder):
    fields = [x + "_us" for x in FRONT + INSIDE]
    fields.insert(fields.index("last_margin_us"), "last_fraction")
    detail = records(table(folder, "gate-path-1893.csv", FLAGS + " ".join(fields)), True)
    rows = records(table(folder, "norm-1893.csv", FLAGS + FIELDS), True)
    for key, r in rows.items():
        require(r["second_phase_us"] == detail[key]["project_us"], "错帧")
        frac, cube = r["norm_fraction"], r["cube_fraction"]
        require(min(frac, cube, r["behind_us"]) >= 0 and frac + cube <= 1.000001, "到达占比")
        gains = [r[name + "_us"] for name in ("quarter", "half", "one", "max_gain")]
        require(sorted(gains) == gains and gains[0] >= 0, "缩短量不单调")
        for g, cap in zip(gains[:3], (0.25, 0.5, 1)):
            require(g <= 40 * cap * frac + 0.00003, "超过可提前时间")
        require(gains[1] <= 2 * gains[0] + 0.000002 and gains[2] <= 2 * gains[1] + 0.000002,
                "边际收益不应增加")
    for length in (128, 2048):
        sample = [rows[1862, length, s, 1] for s in (77, 79)]
        print(length, {k: round(mean(r[k] for r in sample), 4) for k in FIELDS.split()})


if __name__ == "__main__":
    verify(Path(__file__).resolve().parent)
