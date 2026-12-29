"""Analytic intersample rate bound and guard check, for the nominal two-pole model.
This sensitivity run does not edit the frozen manuscript runs or refit any filter.
"""
import numpy as np
import csv,json
from concurrent.futures import ProcessPoolExecutor
import confirm,refine,lifted,control,live_micro
from intersample import TAU1,TAU2,H,DT,OUT
from formal import G as G_NAMES,H as H_NAMES
def limits():
    first,second=TAU1,TAU2
    A=-np.expm1(-H/first)
    B=-np.expm1(-H/second)
    optimum=np.log(second*B/(first*A))/(1/first-1/second)
    assert np.all((optimum>=0)&(optimum<H))
    def multiplier(t):
        return H*(np.exp(-t/second)/B-np.exp(-t/first)/A)/(second-first)
    gain=multiplier(optimum)
    grid=multiplier(np.linspace(0,H,5001)[:,None]).max(0)
    assert abs(gain-grid).max()<1e-8
    # Round the cap down to a whole mm/s.
    vmax=np.floor(900./gain.max())/1000.
    assert gain.max()*vmax<.90 and vmax*DT>=2*.60*.025
    return dict(phase_s=optimum.tolist(),gain=gain.tolist(),peak_gain=float(gain.max()),speed_limit=vmax,
        velocity_upper_bound=float(gain.max()*vmax),rate_m=vmax*DT)
def use_cap():
    """Set the research simulator's rate once in a dedicated process."""
    R=limits()['rate_m']
    lifted.RATE=control.RATE=live_micro.RATE=R
def run(task):
    use_cap()
    mode,item=task
    if mode=='prefix':return refine.one(item)
    confirm.SCALES=[1.]
    return confirm.run(item)
def report():
    print(limits())
    for key in ['cap_prefix','cap_final']:
        with (OUT/(key+'.csv')).open() as f:rows=list(csv.DictReader(f))
        for dom in 'GH':
            for hz in (['_200','_1000'] if key=='cap_prefix' else ['']):
                names=sorted(set(r['name'] for r in rows if r['domain']==dom))
                values=[]
                for tag in ['mimo','micro']:
                    z=[r for r in rows if r['domain']==dom and r['mode']==tag]
                    assert max(float(r['speed'+hz]) for r in z)<.90
                    values.append(np.array([np.mean([[float(r[k+hz]) for k in ['pos','acc','tilt']] for r in z if r['name']==n],axis=0) for n in names]))
                a,b=values
                print(key,dom,hz,a.mean(0),b.mean(0),100*(b.mean(0)/a.mean(0)-1),((a[:,0]>=b[:,0])&(a[:,1]>b[:,1])).sum(),max(float(r['speed'+hz]) for r in rows))
if __name__=='__main__':
    import sys
    if 'report' not in sys.argv:
        (OUT/'rate_bound.json').write_text(json.dumps(limits(),indent=2))
        names=G_NAMES+H_NAMES
        main=[('prefix',(ix,name)) for ix,name in enumerate(names)]
        final=[('final',(k,58881+i+o)) for i,k in enumerate(names) if k!='G03' for o in (0,200)]
        with ProcessPoolExecutor(8) as pool:
            for cases,key in [(main,'cap_prefix'),(final,'cap_final')]:
                rows=[r for part in pool.map(run,cases) for r in part]
                confirm.write(key,rows)
                print(key,len(rows),flush=True)
    report()
