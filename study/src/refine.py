"""Verify the 200 Hz trajectory and replay the same held plant inputs at 1 kHz."""
import os
import sys
import csv
from concurrent.futures import ProcessPoolExecutor

sys.dont_write_bytecode = True
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm
from scipy.signal import lfilter
import dense_match
import formal
import intersample
import policy
import micro
import lifted

START = 500
SEC = 65
OUT = policy.OUT
NAMES = formal.G + formal.H


def refine_plant(u200):
    """Independent matrix exponential and two forward causal IIR recurrences.

    Each element of u200 is constant for five 1 ms intervals. lfilter uses
    the leading zero to align states to the beginning of each interval.
    """
    u = np.repeat(u200, 5, axis=0)
    x = np.zeros_like(u)
    z = np.zeros_like(u)
    defect = 0.
    t1 = intersample.TAU1
    for i,t2 in enumerate(intersample.TAU2):
        A = np.array([[-1./t1, 0., 1./t1],
                      [1./t2, -1./t2, 0.],
                      [0., 0., 0.]])
        f = expm(A/1000.)
        defect = max(defect, abs(np.linalg.matrix_power(f,5)-expm(A/200.)).max())
        z[:,i] = lfilter([0.,f[0,2]], [1.,-f[0,0]], u[:,i])
        drive = f[1,0]*z[:,i] + f[1,2]*u[:,i]
        x[:,i] = lfilter([0.,1.], [1.,-f[1,1]], drive)
    return x,z,defect


def one(job):
    ix,name=job
    dom=name[0]
    seed=12131+ix
    rec=dense_match.prefix(name)
    # Same bounded input reconstruction and same RNG consumption as the
    # 125 s generation underlying the original 65 s high-rate evaluation.
    original=policy.load
    def restricted(key,interp="std"):
        assert key==name and interp=="std"
        return rec
    policy.load=restricted
    try:
        pack=micro.load_segment(name,START,SEC,seed,125)
    finally:
        policy.load=original
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=pack
    full=rec[START*20:(START+125)*20]
    dense=CubicSpline(np.arange(len(full)), full, axis=0)(np.arange(SEC*1000)/50.)
    assert np.array_equal(dense[::5],fine)
    reg,tail=micro.setting(dom)
    result=[]
    for mode,coefs in (("mimo",v),("micro",np.load(OUT/f"micro_{dom}.npy"))):
        e=ell.copy()
        e[:,1:5]+=micro.change(prev,m,coefs)
        idx=np.arange(6)
        u=np.empty((SEC*20,10,6))
        zref=np.empty((SEC*20,6))
        alpha=(np.arange(10)[:,None]+.5)/10
        def record(k,P,B,h,cmd,guard,prior):
            head=h[d+1,idx]
            last=h[d+2,idx]
            u[k]=last+alpha*(head-last)
            zref[k]=h[1]
        coarse,discrepancy,peak=lifted.run(y,m,r,noise,d,b,reg,tail,e,T,W,True,record)
        high,z,defect=refine_plant(u.reshape(-1,6))
        err200,tilt200,res200=micro.actual_metrics(fine,coarse)
        err1000,tilt1000,res1000=micro.actual_metrics(dense,high)
        rodgap=abs(coarse-high[::5]).max()
        zgap=abs(zref-z[::50]).max()
        tipgap=np.linalg.norm(err200-err1000[::5],axis=-1).max()
        assert rodgap<1e-9 and zgap<1e-9 and tipgap<1e-7 and defect<1.e-12
        row=dict(name=name,domain=dom,mode=mode,start=START,seed=seed,reg=reg,tail=tail,
                 max_lifted_error=discrepancy,max_subpeak=peak,max_step_error=defect,
                 rod_gap_m=rodgap,z_gap_m=zgap,tip_gap_m=tipgap,
                 fk200_m=res200,fk1000_m=res1000)
        for hz,err,tilt,x in ((200,err200,tilt200,coarse),
                              (500,err1000[::2],tilt1000[::2],high[::2]),
                              (1000,err1000,tilt1000,high)):
            sc=micro.scores(err,tilt,x,hz)
            assert all(np.isfinite(a) for a in sc.values())
            row.update({f"{key}_{hz}":value for key,value in sc.items()})
        row["delta_acc_pct"]=100*(row["acc_1000"]/row["acc_200"]-1)
        row["delta_pos_pct"]=100*(row["pos_1000"]/row["pos_200"]-1)
        result.append(row)
    return result


def summarize(rows):
    with (OUT/"dense_match.csv").open(encoding="utf-8-sig") as file:
        base={(r["name"],r["mode"]):r for r in csv.DictReader(file)
              if int(r["start"])==START and float(r["reg"])==micro.setting(r["domain"])[0]}
    assert len(rows)==len(base)==56
    assert set(base)=={(r["name"],r["mode"]) for r in rows}
    ovr=max(abs(float(r[k+"_200"])-float(base[r["name"],r["mode"]][k]))
            for r in rows for k in dense_match.METRICS)
    assert ovr<1.e-7
    print("overlap",ovr)
    for k in ("rod_gap_m","z_gap_m","tip_gap_m","max_step_error","speed_1000"):
        print(k,max(float(r[k]) for r in rows))
    fields=("pos_200","pos_1000","acc_200","acc_500","acc_1000","a95_200","a95_1000",
            "amax_200","amax_1000","tilt_1000")
    print("domain mode",*fields)
    for dom in "GH":
        for mode in ("mimo","micro"):
            sel=[r for r in rows if r["domain"]==dom and r["mode"]==mode]
            print(dom,mode,*[round(float(np.mean([float(r[k]) for r in sel])),8) for k in fields])


if __name__=="__main__":
    fn=OUT/"refine.csv"
    if sys.argv[1:]==["summary"]:
        with fn.open(encoding="utf-8") as f:
            rows=list(csv.DictReader(f))
    else:
        rows=[]
        with ProcessPoolExecutor(8) as pool:
            for pair in pool.map(one,enumerate(NAMES)):
                rows.extend(pair)
                print(pair[0]["name"],len(rows),flush=True)
        with fn.open("w",encoding="utf-8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    summarize(rows)
