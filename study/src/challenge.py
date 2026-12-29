"""Post-hoc MPC challenge. The frozen controllers and their result files are read-only.

Run python -B study/src/challenge.py all after the original compare and repeat.
Modes val, formal, and summary are also available for separate execution.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import os
import sys
import time

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
import experiment as ex
import formal

OUT = ex.OUT
WORKERS = 5
DOMAINS = ("G", "H")
KINDS = ("world", "K2")
PENALTIES = (.005, .02, .05, .15)
VALIDATE = tuple(formal.G) + ("H01", "H05", "H09", "H13", "H17", "H21")
CRITERIA = ("pos", "acc")


def write(file, rows):
    if not rows:
        raise RuntimeError("No data: " + file)
    if not file.startswith("challenge"):
        raise ValueError("Output must have challenge prefix")
    with (OUT / (file + ".csv")).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def read(file):
    with (OUT / (file + ".csv")).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


@lru_cache(maxsize=2)
def coefficients(domain):
    # Caches only the trained forecaster. Do not create or replace archived fits.
    fn = OUT / f"arr_{domain}_base_6_2.25.npz"
    if not fn.is_file():
        raise FileNotFoundError(fn)
    with np.load(fn) as ar:
        B = ar["B"]
    return B, ex.chosen(domain, "mimo")[0]


def run_group(args):
    stage, name, start, sec, seed, modes = args
    domain = name[0]
    d, b = ex.plant("base")
    L, R = ex.limits("base")
    y, m, r, _, _, noise = ex.data(name, start, sec, seed)
    B, v = coefficients(domain)
    prev = ex.ar.pred(m, B)
    ell, T, W = ex.geo.references(prev, 6.)
    # Same correction and horizon indexing as experiment.test(tag="mimo").
    # Freeze the geometry at the original forecast. Share it across all runs.
    ell[:, 1:5] += ex.tn.change(prev, m, v)
    ell.flags.writeable = T.flags.writeable = W.flags.writeable = False
    reg, tail = ex.tn.setup(domain)
    rows = []
    for kind, weight in modes:
        t0 = time.perf_counter()
        x, s, diag, box = ex.reach.optimize(
            d, b, ell, T, W, r, noise, "base", reg, tail,
            gain=.25, guard=True, kind=kind, pen=weight)
        elapsed = 1e6 * (time.perf_counter()-t0)/(len(y)-1)
        row, _, _ = ex.evaluate(y, x, s, diag, 6.)
        if not (row["stroke"] <= L+1e-7 and row["cmd"] <= L+1e-6 and
                max(row["cspeed"], row["speed"]) <= R/ex.DT+1e-5):
            raise ArithmeticError("Actuator limits: " + name)
        if box.fails or not np.all(np.isfinite(list(row.values()))):
            raise ArithmeticError("Invalid solution: " + name)
        row.update(stage=stage, name=name, start=start, sec=sec, seed=seed, domain=domain,
                   scenario="base", profile="base", length=6., interp="std", level=1.,
                   mode="mimo" if kind=="plain" else f"mimo_{kind}_{weight:g}",
                   kind=kind, pen=weight, reg=reg, tail=tail, fail=box.fails,
                   constrained_solves=box.solves, solve_us=elapsed)
        rows.append(row)
    return rows


def pool_run(name, jobs):
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i, group in enumerate(pool.map(run_group, jobs), 1):
            rows.extend(group)
            print(name, i, "/", len(jobs), flush=True)
    write(name, rows)
    return rows


def average(rows, metric):
    if not rows:
        raise ValueError("Empty group")
    return float(np.mean([float(x[metric]) for x in rows]))


def select(rows):
    stats, lock = [], []
    for dom in DOMAINS:
        block = [x for x in rows if x["domain"] == dom]
        names = {n for n in VALIDATE if n[0] == dom}
        groups = []
        for mode in dict.fromkeys(x["mode"] for x in block):
            part = [x for x in block if x["mode"] == mode]
            assert len(part) == len(names) and {x["name"] for x in part} == names
            groups.append(dict(domain=dom, mode=mode, kind=part[0]["kind"],
                               pen=float(part[0]["pen"]), n=len(part),
                               **{m:average(part,m) for m in ("pos", "acc", "tilt", "p95")}))
        assert len(groups) == 1+len(KINDS)*len(PENALTIES)
        base = next(x for x in groups if x["mode"]=="mimo")
        for g in groups:
            g.update(mimo_pos=base["pos"], admissible=int(g["pos"]<=base["pos"]))
        stats.extend(groups)
        for family in (*KINDS, "both"):
            cand = [x for x in groups if x["kind"] != "plain"
                    and (family=="both" or x["kind"]==family)]
            feasible = [x for x in cand if x["admissible"]]
            for criterion in CRITERIA:
                fallback = False
                if criterion == "pos":
                    best = min(cand, key=lambda x:(x["pos"], x["acc"], x["pen"], x["kind"]))
                else:
                    fallback = not bool(feasible)
                    allowed = feasible or [x for x in cand if x["pen"] == min(PENALTIES)]
                    best = min(allowed, key=lambda x:(x["acc"], x["pos"], x["pen"], x["kind"]))
                lock.append(dict(family=family, criterion=criterion,
                                 fallback=int(fallback), **best))
    return stats, lock


def validation():
    modes = [("plain", 0.)] + [(k, w) for k in KINDS for w in PENALTIES]
    jobs = [("val", key, 410, 65, 333+i, modes) for i,key in enumerate(VALIDATE)]
    raw = pool_run("challenge_val", jobs)
    stats, lock = select(raw)
    write("challenge_grid", stats)
    write("challenge_lock", lock)
    for row in lock:
        print(row, flush=True)


def testing():
    lock = read("challenge_lock")
    selections = {}
    for dom in DOMAINS:
        selections[dom] = list(dict.fromkeys((r["kind"], float(r["pen"]))
            for r in lock if r["domain"] == dom))
    jobs = []
    for stage in ("compare", "repeat"):
        for name,start,sec,seed,scenario,_,_ in formal.jobs(stage):
            assert scenario == "base"
            jobs.append((stage, name, start, sec, seed, selections[name[0]]))
    raw = pool_run("challenge_test", jobs)
    for stage in ("compare","repeat"):
        write("challenge_"+stage, [r for r in raw if r["stage"]==stage])


def key(r):
    return r["name"], int(r["start"]), int(r["sec"]), int(r["seed"])


def summary():
    # Recheck the base implementation on the same 13 validation jobs before
    # using the frozen main and mimo archives as paired comparators on test.
    val = read("challenge_val")
    frozen = {key(r):r for r in read("extra") if r["mode"] == "mimo"}
    matches = [r for r in val if r["mode"] == "mimo"]
    assert len(matches) == len(frozen) == len(VALIDATE)
    metrics = ("pos", "acc", "tilt", "p95", "a95", "pmax", "amax", "sat", "clip", "guard")
    worst = max(abs(float(r[m])-float(frozen[key(r)][m])) for r in matches for m in metrics)
    print("Validation mismatch versus extra.csv:", worst)
    if worst > 1e-8:
        raise ArithmeticError("Existing mimo and local validation branch differ")
    raw = read("challenge_test")
    lock = read("challenge_lock")
    stages = ("compare", "repeat")
    sources = {s:read(s) for s in stages}
    records, pairs = [], []
    for domain in DOMAINS:
        modes = list(dict.fromkeys(r["mode"] for r in lock if r["domain"] == domain))
        names = formal.G if domain=="G" else formal.H
        runs = {}
        for stage in stages:
            chosen = {tuple(job[:4]) for job in formal.jobs(stage) if job[0][0]==domain}
            current = ([r for r in raw if r["stage"]==stage] +
                       [r for r in sources[stage] if r["mode"] in ("main","mimo")])
            for md in ("main", "mimo", *modes):
                rows = [r for r in current if r["mode"] == md and r["domain"] == domain]
                assert len(rows)==len(chosen) and {key(r) for r in rows}==chosen
                assert all(int(r["fail"])==0 and r["profile"]=="base" and
                           r["scenario"]=="base" and r["interp"]=="std" and
                           float(r["level"])==1 and float(r["length"])==6 for r in rows)
                runs[stage,md] = {key(r):r for r in rows}
            for k in chosen:
                vals = [float(runs[stage,md][k]["ung"]) for md in ("main","mimo",*modes)]
                assert np.ptp(vals)<1e-8
        for stage in (*stages,"balanced"):
            # For each record, average the two second-window seeds first. Then
            # weight each physical window equally for the balanced summary.
            included = stages if stage=="balanced" else [stage]
            groups = {}
            for md in ("main","mimo",*modes):
                group = np.array([[np.mean([average([r for k,r in runs[s,md].items()
                                             if k[0]==name], m) for s in included])
                                   for m in metrics] for name in names])
                groups[md] = group
                row = dict(domain=domain, stage=stage, mode=md, n_records=len(names),
                           n_runs=sum(len(runs[s,md]) for s in included))
                row.update(dict(zip(metrics, group.mean(axis=0))))
                records.append(row)
            # Resample matched whole records only. Percentages use the ratio
            # of record means, not the average of individual relative changes.
            idx = np.random.default_rng(248153).integers(0,len(names),(20000,len(names)))
            for md in modes:
                for base in ("main","mimo"):
                    for j, metric in enumerate(metrics):
                        v = groups[md][:,j]
                        w = groups[base][:,j]
                        diff = v-w
                        lo,hi = np.quantile(diff[idx].mean(axis=1), [.025,.975])
                        pairs.append(dict(domain=domain, stage=stage, mode=md, reference=base,
                            metric=metric, n_records=len(names), value=v.mean(),
                            ref_value=w.mean(), delta=diff.mean(), delta_lo=lo, delta_hi=hi,
                            delta_pct=100*diff.mean()/w.mean() if w.mean() else "",
                            lower_count=int((diff<0).sum()), higher_count=int((diff>0).sum())))
    write("challenge_summary", records)
    write("challenge_paired", pairs)
    for r in records:
        print(r["domain"],r["stage"],r["mode"],
              *(round(r[k],6) for k in ("pos","acc","tilt")))


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv)>1 else "all"
    if action in ("all", "val"):
        validation()
    if action in ("all", "formal"):
        testing()
    if action in ("all", "summary"):
        summary()
