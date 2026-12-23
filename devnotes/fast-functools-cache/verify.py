"""Reconcile the saved evidence with the standard library. Run with assertions enabled."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import geometric_mean, median

here = Path(__file__).resolve().parent


def rows(path):
    return [json.loads(s) for s in (here / path).read_text().splitlines() if s]


def table(path):
    with (here / path).open(newline="") as f:
        return list(csv.DictReader(f))


assert __debug__, "enable assertions"
ref = {r["name"]: r for r in json.loads((here / "checks/reference.json").read_text())}
assert len(ref) == 76
assert sum(len(r["keys"]) for r in ref.values()) == 888
assert sum(r["values"] for r in ref.values()) == 5_001_184
for path, data in (("serial", rows("baseline/serial.jsonl")),
                   ("parallel", table("baseline/products.csv")),
                   ("stress", rows("baseline/stress.jsonl"))):
    for row in data:
        case = ref[row["name"]]
        assert str(row["match"]) == "True" and row["digest"] == case["digest"]
        assert int(row["points"]) == len(case["keys"]) and int(row["values"]) == case["values"]
        assert str(row["gil"]) == str(path == "serial")
        assert int(row["workers"]) == (1 if path == "serial" else 4)
    if path == "stress":
        groups = Counter((r["name"], r["engine"]) for r in data)
        assert len(groups) == 6 and set(groups.values()) == {12}
    else:
        assert len(data) == 76 and {r["name"] for r in data} == set(ref)
    print(path, len(data), "matches")

mixed = rows("baseline/mixed.jsonl")
ok = [r for r in mixed if "sha256" in r["export"]]
bad = [r for r in mixed if "error" in r["export"]]
assert len(mixed) == len({r["model"] for r in mixed}) == 28
assert len(ok) == 21 and len(bad) == 7
assert all(r["live"] == r["fast"] == r["export"] for r in ok)
assert all("error" in r["fast"] and "sha256" in r["live"] for r in bad)
assert sum(len(r["fast"]["calls"]) for r in ok) == 271
assert sum(r["fast"]["count"] for r in ok) == 476_746
print("Mixed probes", len(ok), "matched,", len(bad), "unsupported")

samples = rows("baseline/samples.jsonl")
assert len(samples) == 28
keys = {r["product"]: r["sha256"] for r in samples if r["gil"]}
assert len(keys) == 4
matrix = {}
for r in samples:
    if r["reports"] == 1:
        assert r["sha256"] == keys[r["product"]]
    for engine, runs in r["samples"].items():
        assert len(runs) == r["repeats"]
        for field, value in r["median"][engine].items():
            assert median(t[field] for t in runs) == value
        key = (r["product"], r["gil"], r["threads"], r["reports"], r["batches"], engine)
        matrix[key] = (r["median"][engine], r["sha256"])
for r in table("baseline/matrix.csv"):
    key = (r["product"], r["GIL"] == "True", int(r["workers"]), int(r["reports"]),
           int(r["batches"]), r["engine"])
    times, digest = matrix.pop(key)
    assert r["sha256"] == digest
    assert all(abs(float(r[k]) - v) < .00051 for k, v in times.items())
assert not matrix
for workers, gil in ((1, True), (8, False)):
    ratios = [r["median"]["export"]["wall_ms"] / r["median"]["fast"]["wall_ms"]
              for r in samples if r["threads"] == workers and r["gil"] == gil
              and r["batches"] == r["reports"] == 1]
    assert len(ratios) == 4
    print(workers, "workers, export/Fast C", round(geometric_mean(ratios), 4))

pools = rows("baseline/pools.jsonl")
assert len(pools) == 4 and {r["product"] for r in pools} == set(keys)
for r in pools:
    assert not r["gil"] and r["threads"] == 8 and r["sha256"] == keys[r["product"]]
    for engine, runs in r["samples"].items():
        for kind, values in runs.items():
            assert len(values) == 12 and median(values) == r["median"][engine][kind]
for kind in ("new", "reused"):
    ratios = [r["median"]["export"][kind] / r["median"]["fast"][kind] for r in pools]
    print(kind, "pool, export/Fast C", round(geometric_mean(ratios), 4))

public = rows("pilot/public.jsonl")
assert {r["product"] for r in public} == {"MYGA_US_SEC", "ULSG_US_SEC", "VA_US_SEC"}
assert len(public) == 3
for r in public:
    assert r["sha256"] == ref[r["product"]]["digest"]
    assert r["points"] == len(ref[r["product"]]["keys"])
    assert set(r["samples"]) == {"export", "fast", "pilot"}
    assert all(len(runs) == 6 for runs in r["samples"].values())
    print(r["product"], "median ms", {e: round(median(s["wall_ms"] for s in runs), 1)
                                      for e, runs in r["samples"].items()})
