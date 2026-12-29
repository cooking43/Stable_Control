"""Internal two-pole ablations. Reuse only the two predefined 65 s test prefixes."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import csv,json
from concurrent.futures import ProcessPoolExecutor
import micro as mc
import robust
import formal
import numpy as np

OUT=mc.OUT
MODES=('stage1','beta0','micro')


def fit(dom):
    p=json.loads((OUT/f'micro_{dom}.json').read_text(encoding='utf-8'))
    M=np.stack([np.load(OUT/f'tan_{dom}{i}_micro_6.npy')[0] for i in mc.sources(dom)])
    R=np.zeros_like(M[0])
    R[:-1,:-1]=p['trust']*mc.drift(dom)+1.e-6*np.eye(mc.npar)
    V=(M+R)/M[:,-1,-1][:,None,None]
    V[:,-1,-1]-=1.
    z=np.asarray(p['stage1'])
    assert min(z)>=0 and abs(z.sum()-1.)<1.e-10
    t=robust.solution((z@V.reshape(len(V),-1)).reshape(V.shape[1:]))
    L=robust.cost(V,t)
    assert abs(max(L)-p['m'])<1.e-9
    assert abs(max(L)-z@L-p['stage1_gap'])<1.e-9
    t[:-1]+=mc.predictive_fit(dom)[:-1]
    noangle,q=robust.robust_fit(dom,p['eta'],p['trust'],0.,'micro')
    assert abs(q['ceiling']-p['ceiling'])<1.e-8
    assert max(q['loss'])<=p['ceiling']+1.e-8 and q['stage2_gap']<1.e-5
    print(dom,'stage1',max(L),'gap',max(L)-z@L,'beta0',max(q['loss']),
          'ceiling',p['ceiling'],'gap',q['stage2_gap'],flush=True)
    return {'stage1':t,'beta0':noangle,'micro':np.load(OUT/f'micro_{dom}.npy')}


def run(job):
    name,start,seed,params=job
    dom=name[0]
    assert start in (500,675)
    fine,y,m,r,noise,d,b,prev,v,ell,T,W=mc.load_segment(name,start,65,seed,125)
    rows=[]
    for mode in MODES:
        e1=ell.copy()
        e1[:,1:5]+=mc.change(prev,m,params[mode])
        X,gap,peak=mc.lifted.run(y,m,r,noise,d,b,*mc.setting(dom),e1,T,W,True)
        e,tilt,_=mc.actual_metrics(fine,X)
        rows.append(dict(name=name,domain=dom,start=start,seed=seed,mode=mode,
            discrepancy=gap,subpeak=peak,**mc.scores(e,tilt,X,200)))
    return rows


def compare(rows):
    with (OUT/'micro.csv').open(newline='') as f:
        archive={(r['name'],int(r['start']),int(r['seed'])):r for r in csv.DictReader(f)}
    assert len(rows)==168 and len(archive)==56
    seen=set()
    worst=0.
    for row in rows:
        key=(row['name'],row['start'],row['seed'])
        ref=archive[key]
        assert (key,row['mode']) not in seen
        seen.add((key,row['mode']))
        if row['mode']=='micro':
            worst=max(worst,max(abs(float(ref[k])-row[k]) for k in ('pos','acc','tilt','p95','a95','rod')))
    print('full replay max gap',worst,flush=True)
    assert worst<1.e-7
    for dom in 'GH':
        for mode in MODES:
            sel=[r for r in rows if r['domain']==dom and r['mode']==mode]
            print(dom,mode,*[float(np.mean([r[k] for r in sel])) for k in ('pos','acc','tilt','p95','a95','rod')],flush=True)


if __name__=='__main__':
    coefs={dom:fit(dom) for dom in 'GH'}
    jobs=[(name,start,12131+i+offset,coefs[name[0]]) for start,offset in ((500,0),(675,200))
          for i,name in enumerate(formal.G+formal.H)]
    with ProcessPoolExecutor(10) as pool:
        rows=[r for block in pool.map(run,jobs) for r in block]
    compare(rows)
    with (OUT/'high_ablation.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
