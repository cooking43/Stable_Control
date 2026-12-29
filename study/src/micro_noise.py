"""Frozen 200 Hz matched MIMO/micro stress comparison on 13 existing input prefixes."""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
import micro
import lifted
import policy
import formal
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, sosfiltfilt

OUT = policy.OUT
MODES = ("mimo", "micro")
CASES = [("std", a) for a in (0., .5, 1., 2.)] + [("raw", 1.)]


def prefix(name, interp):
    """Match policy.load without accessing later windows."""
    g = name.startswith("G") and interp == "std"
    folder = "records" if g else "20Hz"
    a = np.loadtxt(policy.ROOT / "data" / folder / f"{name}.csv", delimiter=",",
                   skiprows=1, max_rows=700 * (2 if g else 20))
    assert 625 < a[-1, 0] < 701
    if g:
        y = CubicSpline(a[:, 0], a[:, 1:])(np.arange(0., a[-1, 0], policy.DT))
    else:
        y = a[:, 1:]
        if name.startswith("H") and interp == "std":
            y = sosfiltfilt(butter(4, 1., fs=20, output="sos"), y, axis=0)
    return y - y[:1200].mean(axis=0)


def job(spec):
    name, seed, interp, level = spec
    dom = name[0]
    # Draw all 125 seconds, hull first, then rod feedback, exactly as in policy.data.
    source = prefix(name, interp)
    old = policy.load
    try:
        policy.load = lambda key, kind="std": source
        y, m, r, _, _, noise = policy.data(name, 500, 125, seed, interp, level)
    finally:
        policy.load = old
    fine = CubicSpline(np.arange(len(y)), y, axis=0)(np.arange(65 * 200)/10)
    y, m, r, noise = [a[:1301] for a in (y, m, r, noise)]
    d, b = policy.plant("base")
    reg, tail = micro.setting(dom)
    with np.load(policy.ROOT / "models" / f"{dom}.npz", allow_pickle=False) as model:
        prev = micro.pred(m, model["B"])
        vec = np.r_[model["mimo"], 1.]
    ell, T, W = micro.geo.references(prev, 6.)
    output = []
    for mode, v in (("mimo", vec), ("micro", np.load(OUT / f"micro_{dom}.npy", allow_pickle=False))):
        target = ell.copy()
        target[:, 1:5] += micro.change(prev, m, v)
        X, diff, peak = lifted.run(y, m, r, noise, d, b, reg, tail, target, T, W, True)
        e, tilt, fk = micro.actual_metrics(fine, X)
        output.append(dict(name=name, domain=dom, mode=mode, start=500, seed=seed,
                           interp=interp, level=level, reg=reg, tail=tail, hz=200,
                           discrepancy=diff, subpeak=peak, fk=fk, **micro.scores(e, tilt, X, 200)))
    return output


def main():
    selected = formal.G + [f"H{i:02}" for i in (1, 5, 9, 13, 17, 21)]
    jobs = [(name, 12131 + ix, interp, level) for interp, level in CASES
            for ix, name in enumerate(formal.G + formal.H) if name in selected]
    rows = []
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 10) as pool:
        for i, pair in enumerate(pool.map(job, jobs)):
            rows.extend(pair)
            if i % 13 == 12:
                print("Completed pairs", i+1, flush=True)
    assert len(rows) == 130
    refs = {}
    for file, mode in (("micro.csv", "micro"), ("foh_test.csv", "mimo")):
        with (OUT / file).open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["mode"] == mode and row["start"] == "500" and row["name"] in selected:
                    if mode == "mimo" and float(row["reg"]) != micro.setting(row["domain"])[0]:
                        continue
                    refs[row["name"], mode] = row
    baseline = [r for r in rows if r["level"] == 1. and r["interp"] == "std"]
    assert len(baseline) == len(refs) == 26
    for k in ("pos", "acc", "tilt", "rod", "p95", "a95", "speed", "stroke"):
        err = max(abs(r[k] - float(refs[r["name"], r["mode"]][k])) for r in baseline)
        print("Archive check", k, err)
        assert err < 1e-6
    with (OUT / "micro_noise.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for dom in "GH":
        for interp, level in CASES:
            a = [r for r in rows if r["domain"] == dom and r["interp"] == interp and r["level"] == level]
            b, c = [np.array([[r[k] for k in ("pos", "acc", "tilt", "rod")] for r in a
                              if r["mode"] == mode]) for mode in MODES]
            print(dom, interp, level, np.round(b.mean(0), 5), np.round(c.mean(0), 5),
                  np.round(100 * (1-c.mean(0)/b.mean(0)), 3),
                  sum((b[:, 0] >= c[:, 0]) & (b[:, 1] > c[:, 1])))


if __name__ == "__main__":
    main()
