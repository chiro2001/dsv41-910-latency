"""按单个操作及其余开关构造同帧配对，保留每个上下文的结果。"""
import csv
from itertools import product
from math import prod
from pathlib import Path
from statistics import mean
import sys

from crossover import CASES
from flat_pairs import indexed, first, parent, paired
from gate_scale import MATRIX
from verify import require


# 从左到右变化越来越快。名称相同的操作可在不同的父本和搭配下重试。
LAYOUT = ("entry", "direct", "matched")
SCALE = ("w2_scale", "default", "pre", "previous")
READY = ("w2_ready", "default", "early")
GATE = ("gate", "default", "pair")
FIX = ("gate_pipe", "default", "fix")
WAIT = ("post_wait", "front", "late")
PLANS = {
    2510: (LAYOUT, READY, SCALE),
    2526: (LAYOUT, ("w1_slots", "alternate", "ring"), ("w1_issue", "hold", "next", "prime")),
    2542: (LAYOUT, ("window", "load", "qk"), ("sparse_join", "all", "extra", "paired")),
    2558: (("notify", "forward", "reverse"), ("peers", "up", "down", "rotate"), WAIT),
    2584: (GATE, ("post_order", "default", "reverse_old", "reverse_fixed"), WAIT),
    2600: (("gate", "default", "split", "pair"), READY, SCALE[:3]),
    2629: (LAYOUT, ("first_b", "single", "double"), ("w1_a", "default", "l1", "l0a")),
    2645: (WAIT, ("post_fan", "single", "two", "four", "even_odd", "mod4", "columns")),
    2661: (LAYOUT, GATE, ("w2", "default", "pre", "pre_ready")),
    2677: (("return", "whole", "halves"), ("pad", "0", "1", "2", "4", "8", "16")),
    2693: (LAYOUT, ("grant", "all", "fix", "pair", "defer", "drain", "drain_defer")),
    3042: (LAYOUT, ("w1_tail", "original", "nine", "paired", "thirds", "skip11", "twenty")),
    3026: (LAYOUT, ("sparse_ids", "two", "packed"), ("page_lookup", "each", "equal", "xor")),
    3009: (LAYOUT, ("w2_start", "lighter", "fixed"), ("w2_anchor", "compact", "first", "last")),
    2993: (LAYOUT, ("residual", "late", "early"), ("lead", "none", "index", "bias")),
    2977: (LAYOUT, ("initial_flags", "five", "one"), ("wob_l0b", "0", "1", "2")),
    2961: (LAYOUT, ("woa_move", "none", "01", "23", "45", "05", "14")),
    2945: (LAYOUT, ("woa_l1", "pieces", "whole"), ("woa_l0b", "0", "1", "2")),
    2929: (("sender", "42", "36"), ("rows", "0", "4", "8", "12", "16", "20")),
    2901: (("permission", "12", "8"), ("post_fan", "single", "two"),
           ("swap", "last6", "first6", "last12")),
    2872: (("mapping", "argument", "constant"), ("start", "0", "6", "12", "18", "21", "24")),
    2846: (("invalidate", "poll", "ahead"), ("fence", "each", "group"), ("width", "2", "4", "7")),
    2830: (("permission", "12", "8"), ("grant", "all", "fix"), ("post_fan", "single", "two", "even_odd")),
    2814: (LAYOUT, ("w2_jump", "none", "4", "6", "8", "10", "12")),
    2788: (("copy", "first", "second"), ("rows", "0", "4", "8", "12", "16", "20")),
    2761: (("release", "after", "before"), ("cast", "late", "early"),
           ("params", "query", "both", "rotary")),
    2745: (LAYOUT, ("k192", "256", "320"), ("narrow", "default", "wide64", "wide128")),
    2729: (("sender", "42", "36"), ("prefix", "none", "sync", "mask2", "read2", "mask1", "read1")),
    2709: (FIX, ("ids", "default", "early"), ("top6", "default", "split", "norm")),
}
FIELDS = ("start parent operation variant context source target mean_us p95_us wins p95_wins "
          "weak_mean_us weak_p95_us parent_us parent_p95_us parent_wins parent_p95_wins")


def controls(start):
    axes = PLANS[start]
    ids = (sum(MATRIX, ()) if start == 2600 else tuple(range(first(start), start)))
    require(len(ids) == len(set(ids)) == prod(len(axis)-1 for axis in axes), "构建与开关数不符")
    keys = list(product(*(a[1:] for a in axes)))
    cases = dict(zip(keys, ids, strict=True))
    for point, target in cases.items():
        for i, (axis, choice) in enumerate(zip(axes, point, strict=True)):
            name, default, *_ = axis
            if name == "rows":
                default = "12"
            if choice == default:
                continue
            prior = default
            if name == "w1_issue" and choice == "prime":
                prior = "next"
            if name == "w2" and choice == "pre_ready":
                prior = "pre"
            if name == "post_order" and choice == "reverse_fixed":
                prior = "reverse_old"
            if name == "params" and choice == "rotary":
                prior = "both"
            if name == "narrow" and choice == "wide128":
                prior = "wide64"
            if name == "prefix":
                prior = {"mask2": "sync", "read2": "mask2", "read1": "mask1"}.get(choice, default)
            source = cases[point[:i]+(prior,)+point[i+1:]]
            other = [f"{a[0]}={x}" for j, (a, x) in enumerate(zip(axes, point, strict=True)) if i != j]
            yield name, prior+"-"+choice, "|".join(other), source, target


def evidence(start, groups):
    base = 2397 if start == 2600 else parent(start)
    require(set(groups) == set(CASES) and all(len(g) == 4 for g in groups.values()), "四条件四种子")
    frames = [r for g in groups.values() for r in g]
    for op, choice, ctx, a, b in controls(start):
        worst = [round(min(mean(r[a][j]-r[b][j] for r in g) for g in groups.values()), 3)
                 for j in (0, 1)]
        yield start, base, op, choice, ctx, a, b, *paired(frames, a, b), *worst, *paired(frames, base, b)


def collect(folder, start):
    if start == 2600:
        from gate_scale import ORDER
        from breadth import FIELDS as fields
        from crossover import SEEDS, validate_frame
        from verify import table
        rows = {}
        for run, seed in enumerate(SEEDS, start):
            data = table(folder, f"quick-{run}.csv", fields, ("steady", "mixed"))
            for (mode, length), frame in validate_frame(data, run, seed, ORDER).items():
                rows[seed, mode, length] = frame
    else:
        rows = indexed(folder, start)
    groups = {case: [v for (_, m, n), v in rows.items() if (m, n) == case] for case in CASES}
    return list(evidence(start, groups))


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    starts = [int(s) for s in sys.argv[1:]]
    require(starts and len(set(starts)) == len(starts), "指定要复算的首批编号，不可重复")
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(FIELDS.split())
    for n in starts:
        out.writerows(collect(root, n))
