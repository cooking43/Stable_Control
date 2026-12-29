"""Fixed protocol: use the final 40 s at 855, scoring 860..895 at 200 Hz.
No fit/selection depends on this interval. G03 ends at 859.5 and cannot be scored.
"""
from micro import load_segment,setting,change,OUT,lifted,actual_metrics,np
from formal import G,H
from experiment import rms
from concurrent.futures import ProcessPoolExecutor
import csv,hashlib,json
from pathlib import Path
SCALES=[1.,.8,1.25,2.]
def run(task):
    name,seed=task
    dom=name[0]
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=load_segment(name,855,40,seed,41)
    assert len(fine)==8000 and len(y)==801
    reg,tail=setting(dom)
    rows=[]
    for tag in ['mimo','micro']:
        ref=ell.copy()
        ref[:,1:5]+=change(prev,m,v if tag=='mimo' else np.load(OUT/f'micro_{dom}.npy'))
        for scale in SCALES:
            X,diff,peak=lifted.run(y,m,r,noise,d,b,reg*scale,tail,ref,T,W,True)
            err,tilt,residual=actual_metrics(fine,X)
            e=err[1000:];x=X[1000:]
            a=np.linalg.norm(np.diff(e,n=2,axis=0)*200**2,axis=1)
            pos=np.linalg.norm(e,axis=1)*1000.
            speed=np.diff(x,axis=0)*200
            rows.append(dict(name=name,domain=dom,start=855,seed=seed,mode=tag,scale=scale,reg=reg*scale,tail=tail,
                    discrepancy=diff,subpeak=peak,fk=residual,pos=rms(pos),acc=rms(a),tilt=rms(tilt[1000:]),rod=rms(speed),
                    p95=np.percentile(pos,95),a95=np.percentile(a,95),amax=a.max(),speed=abs(speed).max(),stroke=abs(x).max()))
    return rows
def write(fname,rows):
    with (OUT/(fname+'.csv')).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def report(rows):
    rng=np.random.default_rng(8085)
    data=[];pairs=[]
    for dom,records in [('G',[k for k in G if k!='G03']),('H',H)]:
        boot=rng.integers(len(records),size=(20000,len(records)))
        for scale in SCALES:
            by={}
            for tag in ['mimo','micro']:
                fields='pos acc tilt p95 a95 amax rod'.split()
                sub=[r for r in rows if r['domain']==dom and float(r['scale'])==scale and r['mode']==tag]
                assert len(sub)==len(records)*2
                by[tag]=np.array([[[float(r[k]) for k in fields] for r in sub if r['name']==name] for name in records]).mean(axis=1)
                V=by[tag]
                if tag=='mimo' and scale==1.:base=V
                pct=100*(V.mean(0)/base.mean(0)-1)
                lo,hi=np.percentile(100*(V[boot].mean(1)/base[boot].mean(1)-1),[2.5,97.5],axis=0)
                out=dict(domain=dom,scale=scale,mode=tag,**dict(zip(fields,V.mean(0))))
                for i,k in enumerate(fields):
                    out.update({k+'_pct':pct[i],k+'_lo':lo[i],k+'_hi':hi[i]})
                out.update(both=int(((V[:,0]<=base[:,0])&(V[:,1]<base[:,1])).sum()),pw=int((V[:,0]<=base[:,0]).sum()),aw=int((V[:,1]<base[:,1]).sum()),
                    maxspeed=max(float(r['speed']) for r in sub),maxstroke=max(float(r['stroke']) for r in sub))
                print(dom,scale,tag,*[round(float(out[k]),5) for k in 'pos acc pos_pct acc_pct tilt p95_pct both pw aw'.split()],flush=True)
                data.append(out)
                for name,z,b in zip(records,V,base):
                    pairs.append(dict(name=name,domain=dom,scale=scale,mode=tag,**dict(zip(fields,z)),pos_pct=100*(z[0]/b[0]-1),acc_pct=100*(z[1]/b[1]-1)))
    write('confirm_summary',data);write('confirm_pairs',pairs)
if __name__=='__main__':
    import sys
    if 'report' in sys.argv:
        report(list(csv.DictReader((OUT/'confirm.csv').open())))
    else:
        files=[Path(__file__),*[Path(__file__).with_name(k+'.py') for k in ['micro','lifted','policy','tangent','control']],*[OUT/f'micro_{d}.npy' for d in 'GH'],*[OUT.parent/'models'/f'{d}.npz' for d in 'GH']]
        (OUT/'confirm_lock.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2))
        jobs=[(key,58881+off+i) for i,key in enumerate(G+H) if key!='G03' for off in [0,200]]
        with ProcessPoolExecutor(8) as pool:
            rows=[r for bundle in pool.map(run,jobs) for r in bundle]
        write('confirm',rows)
        report(rows)
