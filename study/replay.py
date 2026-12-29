"""Replay only the frozen scale=1 comparison into runs/, without replacing the archive."""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
import sys

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
import confirm

RECORDS = {name: i for i, name in enumerate(confirm.G + confirm.H) if name != "G03"}


def simulate(task):
    confirm.SCALES = [1.0]
    return confirm.run(task)


def key(row):
    return row["name"], int(row["seed"]), row["mode"]


def check(rows, names):
    with (HERE / "result/confirm.csv").open(encoding="utf-8-sig", newline="") as stream:
        ref = {key(r): r for r in csv.DictReader(stream)
               if r["name"] in names and float(r["scale"]) == 1.0}
    assert len(ref) == len(rows) == 4 * len(names) and set(ref) == set(map(key, rows))
    for col in ("pos", "acc", "tilt"):
        gap = max(abs(r[col] - float(ref[key(r)][col])) for r in rows)
        print(f"Maximum absolute difference from archive ({col}): {gap:.3g}")
        if not gap < 1e-4:
            raise ValueError(f"Inspect the model, input files, and numerical environment for {col}.")
    for domain in "GH":
        subset = [name for name in names if name.startswith(domain)]
        if not subset:
            continue
        def metric(name, tag, col):
            return mean(r[col] for r in rows if r["name"] == name and r["mode"] == tag)
        both = sum(metric(n, "micro", "pos") <= metric(n, "mimo", "pos") and
                   metric(n, "micro", "acc") < metric(n, "mimo", "acc") for n in subset)
        print(f"{domain} | joint improvements: {both}/{len(subset)}")
        for field, unit in [("pos", "mm"), ("acc", "m/s^2"), ("tilt", "deg")]:
            a, b = (mean(metric(n, tag, field) for n in subset) for tag in ("mimo", "micro"))
            print(f"  {field}: {a:.5f} -> {b:.5f} {unit} ({100*(b/a-1):+.2f}%)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", nargs="+", choices=list(RECORDS), default=list(RECORDS))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1 or not __debug__:
        parser.error("Use at least one worker and run without -O.")
    names = list(dict.fromkeys(args.records))
    for name in names:
        group = "records" if name.startswith("G") else "20Hz"
        if not (HERE / "data" / group / f"{name}.csv").is_file():
            parser.error("Prepare the records first: python -X utf8 study/reproduce.py data")
    tasks = [(name, 58881 + offset + RECORDS[name]) for name in names for offset in (0, 200)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        for i, pair in enumerate(pool.map(simulate, tasks), 1):
            rows.extend(pair)
            print(f"{i:2d}/{len(tasks)} {pair[0]['name']} seed {pair[0]['seed']}", flush=True)
    out = HERE.parent / "runs"
    out.mkdir(exist_ok=True)
    path = out / ("replay.csv" if len(names) == len(RECORDS) else "subset.csv")
    with path.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} simulations to {path}")
    check(rows, names)


if __name__ == "__main__":
    main()
