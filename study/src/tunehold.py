"""Separate high-rate validation. Freeze forecasts and use MIMO alone to choose slew."""
import lifted as l
from intersample import *
def sample(args):
    name,seed,start,phase,configs=args
    dom=name[0]
    y,m,r,_,_,noise=pol.data(name,start,65 if phase=='val' else 125,seed)
    n=65*20
    if phase=='val':
        yfine=CubicSpline(np.arange(len(y)),y,axis=0)(np.arange(n*10)/10)
        y,m,r,noise=[np.vstack((t,t[-1])) for t in [y,m,r,noise]]
    else:yfine=CubicSpline(np.arange(len(y)),y,axis=0)(np.arange(n*10)/10)
    y,m,r,noise=[t[:n+1] for t in [y,m,r,noise]]
    d,b=pol.plant('base')
    with np.load(pol.ROOT/'models'/f'{dom}.npz') as ar:
        prev=arrival.pred(m,ar['B'])
        lag,T,W=geo.references(prev,LENGTH)
        coefs={key:np.r_[ar[key],1.] for key in MODES}
    rows=[]
    for mode in (['mimo'] if phase=='val' else MODES):
        e=lag.copy()
        e[:,1:5]+=tangent.change(prev,m,coefs[mode])
        for reg,tail in configs:
            X,diff,peak=l.run(y,m,r,noise,d,b,reg,tail,e,T,W,True)
            err,tilt,residual=actual_metrics(yfine,X)
            info=scores(err,tilt,X,200)
            rows.append(dict(name=name,domain=dom,mode=mode,seed=seed,start=start,reg=reg,tail=tail,discrepancy=diff,subpeak=peak,**info))
    return rows
def batch(jobs,phase):
    with ProcessPoolExecutor(12) as pool,(OUT/f'foh_{phase}.csv').open('w',newline='') as f:
        for i,g in enumerate(pool.map(sample,jobs)):
            if not i:w=csv.DictWriter(f,fieldnames=g[0]);w.writeheader()
            w.writerows(g);f.flush()
            print(i+1,flush=True)
if __name__=='__main__':
    import sys
    if sys.argv[1]=='val':
        DEV=formal.G+['H01','H05','H09','H13','H17','H21']
        batch([(key,333+ix,410,'val',[(g,t) for g in [.001,.004,.016,.064,.25] for t in [.1,1.]]) for ix,key in enumerate(DEV)],'val')
    else:
        with (OUT/'foh_val.csv').open() as f:rows=list(csv.DictReader(f))
        best={}
        for dom in 'GH':
            def mean(g,t,k):return np.mean([float(r[k]) for r in rows if r['domain']==dom and float(r['reg'])==g and float(r['tail'])==t])
            c=[(g,t) for g in [.001,.004,.016,.064,.25] for t in [.1,1.]]
            best[dom]=[min(c,key=lambda p:mean(*p,'pos')), min(c,key=lambda p:mean(*p,'pos')+mean(*p,'acc'))]
            print(dom,best[dom])
        batch([(key,12131+i+off,start,'test',list(dict.fromkeys(best[key[0]]))) for start,off in [(500,0),(675,200)] for i,key in enumerate(formal.G+formal.H)],'test')
