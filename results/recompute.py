"""Recompute all matched summaries with Python 3.10+ and the standard library."""
import csv
import math
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent


def read(filename):
    with (root / filename).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def saved(rows, metric):
    ratios = [float(r[metric]) / float(r["ref_" + metric]) for r in rows]
    return 100 * (1 - math.exp(mean(math.log(v) for v in ratios)))


pairs = read("paired.csv")
assert len(pairs) == 384 * 3
for spec in read("summary.csv"):
    scope = spec["scope"]
    subset = [
        r for r in pairs
        if (r["ref"], r["candidate"]) == (spec["ref"], spec["candidate"])
        and (scope == "all" or any(scope == key + " " + r[key]
                                   for key in ("workload", "period", "watermark")))
    ]
    assert len(subset) == int(spec["n"])
    assert len({(r["period"], r["workload"], r["rep"]) for r in subset}) == len(subset)
    assert sum(float(r["seconds"]) < float(r["ref_seconds"]) for r in subset) == int(spec["wins"])
    for key in ("requests", "first", "full", "ref_preempt", "preempt"):
        assert sum(int(r[key]) for r in subset) == int(spec[key])
    for metric in ("seconds", "tpot", "ttft", "p95itl"):
        assert abs(saved(subset, metric) - float(spec[metric + "_saved"])) < 0.00051
        for field in (metric, "ref_" + metric):
            assert abs(median(float(r[field]) for r in subset) - float(spec[field])) < 0.000006
    if scope == "all":
        print(spec["ref"], "->", spec["candidate"], len(subset),
              "batch / TPOT / TTFT saved (%)",
              *(round(saved(subset, metric), 3) for metric in ("seconds", "tpot", "ttft")))
print("All summaries agree with the paired data.")
