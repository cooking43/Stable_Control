"""Retrospective dense smoothness challenge, only the two 65 s high-rate replays."""
import os
import sys
import csv
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import micro
import lifted
import formal
import policy
import numpy as np
from scipy.signal import butter, sosfiltfilt
from scipy.interpolate import CubicSpline

OUT = micro.OUT
GAMMA = {
    "G": (.0004, .0006, .0008, .001, .00125, .0015, .002, .003, .004),
    "H": (.001, .002, .003, .004, .005, .006, .008, .012, .016),
}
WINDOWS = ((500, 0), (675, 200))
NAMES = formal.G + formal.H
MODES = ("mimo", "micro")
METRICS = ("pos", "acc", "tilt", "rod", "p95", "a95", "amax", "speed", "stroke")


def prefix(name):
    # Preserve policy.load's preprocessing, but bound the physical input file
    # read well before the unused 855 s holdout, including the spline/filter.
    if name[0] == "G":
        rec = np.loadtxt(policy.ROOT/"data"/"records"/(name+".csv"),
                         delimiter=",", skiprows=1, max_rows=1690)
        assert 800 < rec[-1,0] < 855
        y = CubicSpline(rec[:,0], rec[:,1:])(np.arange(0,rec[-1,0],policy.DT))
    else:
        rec = np.loadtxt(policy.ROOT/"data"/"20Hz"/(name+".csv"),
                         delimiter=",", skiprows=1, max_rows=845*20)
        assert 800 < rec[-1,0] < 855
        y = sosfiltfilt(butter(4,1.,fs=20,output="sos"),rec[:,1:],axis=0)
    return y-y[:1200].mean(axis=0)


def replay(job):
    ix, name = job
    dom = name[0]
    micro_v = np.load(OUT/f"micro_{dom}.npy")
    y0 = prefix(name)
    def restricted(key, interp="std"):
        assert key==name and interp=="std"
        return y0
    rows = []
    # Worker-local and temporary: preserve micro.load_segment and the exact
    # 125 s random stream while preventing a full-record read in policy.data.
    original = policy.load
    policy.load = restricted
    try:
        for start, add in WINDOWS:
            seed = 12131 + ix + add
            pack = micro.load_segment(name, start, 65, seed, 125)
            fine,y,m,r,noise,d,b,prev,v,ell,T,W = pack
            assert len(y)==1301 and len(fine)==13000
            for mode, coef in (("mimo",v), ("micro",micro_v)):
                target = ell.copy()
                target[:,1:5] += micro.change(prev, m, coef)
                for reg in GAMMA[dom]:
                    X,diff,peak = lifted.run(y,m,r,noise,d,b,reg,.1,target,T,W,True)
                    e, tilt, residual = micro.actual_metrics(fine, X)
                    info = micro.scores(e, tilt, X, 200)
                    assert all(np.isfinite(val) for val in info.values())
                    rows.append(dict(name=name, domain=dom, start=start, seed=seed,
                                     mode=mode, reg=reg, tail=.1, hz=200,
                                     discrepancy=diff, subpeak=peak, fk_max=residual, **info))
    finally:
        policy.load = original
    return rows


def run():
    assert len(NAMES)==28
    with ProcessPoolExecutor(8) as pool, (OUT/"dense_match.csv").open(
            "w",encoding="utf-8",newline="") as fh:
        for j, rows in enumerate(pool.map(replay,enumerate(NAMES))):
            assert len(rows)==36
            if not j:
                writer=csv.DictWriter(fh,fieldnames=rows[0])
                writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            print(j+1,NAMES[j],36*(j+1),flush=True)


def read(name):
    with (OUT/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["name"], int(r["start"]), int(r["seed"]), r["mode"]


def summarize():
    raw = read("dense_match.csv")
    by_run = {(key(r),float(r["reg"])):r for r in raw}
    expected = {((name,start,12131+i+offset,mode),reg)
                for i,name in enumerate(NAMES) for start,offset in WINDOWS
                for mode in MODES for reg in GAMMA[name[0]]}
    assert set(by_run)==expected and len(raw)==len(expected)==1008
    assert all(float(r["tail"])==.1 and int(r["hz"])==200 for r in raw)
    # Read the frozen comparison data only after completing the full grid.
    reference = {key(r):r for r in read("micro.csv")}
    reference.update({key(r):r for r in read("foh_test.csv") if r["mode"]=="mimo"
                      and float(r["reg"])==micro.setting(r["domain"])[0]
                      and float(r["tail"])==.1})
    assert len(reference)==112
    differences = {field:max(abs(float(r[field])-float(by_run[k,micro.setting(k[0][0])[0]][field]))
                              for k,r in reference.items()) for field in METRICS}
    print("Max overlap differences",differences)
    if max(differences.values())>1e-7:
        raise ArithmeticError("Unexpected deviation at the standard settings")
    output=[]
    for domain in GAMMA:
        names = [n for n in NAMES if n[0]==domain]
        default = micro.setting(domain)[0]
        # Group by physical record. Average the two window scores, then
        # average the records. No window-specific or record-specific tuning.
        data={}
        entries={}
        for mode in MODES:
            for reg in GAMMA[domain]:
                part=[r for r in raw if r["domain"]==domain and r["mode"]==mode
                      and float(r["reg"])==reg]
                entries[mode,reg]=part
                data[mode,reg]=np.array([[[float(r[f]) for f in METRICS]
                     for r in part if r["name"]==name] for name in names]).mean(axis=1)
        avg={k:a.mean(axis=0) for k,a in data.items()}
        base=data["mimo",default]
        threshold=avg["mimo",default][0]
        chosen={}
        for mode in MODES:
            eligible=[g for g in GAMMA[domain] if avg[mode,g][0]<=threshold]
            if not eligible:
                raise ValueError("No feasible candidate: "+mode)
            chosen[mode]=min(eligible,key=lambda g:(avg[mode,g][1],avg[mode,g][0],g))
        ref=data["mimo",chosen["mimo"]]
        indices=np.random.default_rng(457812).integers(0,len(names),(20000,len(names)))
        for (mode,reg),values in data.items():
            part=entries[mode,reg]
            row=dict(domain=domain,mode=mode,reg=reg,tail=.1,n_records=len(names),n_runs=len(part),
                     original_reg=default,threshold_mm=threshold,
                     feasible=int(avg[mode,reg][0]<=threshold),selected=int(reg==chosen[mode]),
                     best_mimo_reg=chosen["mimo"],**dict(zip(METRICS,avg[mode,reg])))
            row.update(max_discrepancy=max(float(r["discrepancy"]) for r in part),
                       max_subpeak=max(float(r["subpeak"]) for r in part),
                       max_fk_error=max(float(r["fk_max"]) for r in part),
                       max_speed=max(float(r["speed"]) for r in part),
                       max_stroke=max(float(r["stroke"]) for r in part))
            for j,field in enumerate(("pos","acc","tilt")):
                row[field+"_vs_original_pct"]=100*(values[:,j].mean()/base[:,j].mean()-1)
                row[field+"_vs_best_mimo_pct"]=100*(values[:,j].mean()/ref[:,j].mean()-1)
                row[field+"_lower_n"]=int(np.sum(values[:,j]<ref[:,j]))
                # Descriptive interval conditional on the fixed selected weights.
                boot=100*(values[:,j][indices].mean(axis=1)/ref[:,j][indices].mean(axis=1)-1)
                row[field+"_lo"],row[field+"_hi"]=np.quantile(boot,[.025,.975])
            row["both_lower_n"]=int(np.all(values[:,:2]<ref[:,:2],axis=1).sum())
            output.append(row)
            if row["selected"]:
                print("Selected:",row)
    with (OUT/"dense_summary.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=output[0])
        writer.writeheader()
        writer.writerows(output)


if __name__=="__main__":
    if sys.argv[1:]!=["summary"]:
        run()
    summarize()
