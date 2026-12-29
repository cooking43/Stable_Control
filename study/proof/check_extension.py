"""Recompute the two-stage, record-wise certificates and validation locks.

Run from the project root after study/src/robust.py and the robval stage.
This script only writes study/proof/extension_checks.json. It never uses the
supplementary evaluation windows. Prefix tests start at the already reconstructed
measurement stream and do not claim the offline reconstruction is causal.
"""
import sys
sys.dont_write_bytecode=True
import csv
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
from check import HERE,np,policy,geo,arrival,hashlib,json
import reach
import tangent as tn
import robust
import extension
import experiment

OUT=policy.OUT
TRAIN={'G':(1,4,7),'H':(1,5,9,13,17,21)}
VALID={'G':tuple(range(1,8)),'H':TRAIN['H']}
GRID=[f'max_{a}_{s}_{w}' for a,s,w in product((.1,.4),(.1,.4),(.05,.4))]
STEPS=np.array([0,1,2,3,4,5,6,8,10,12,15,18,22,27,33,40,48])
SCALE=np.array([1.,2.,3.])
N=12*48
assert N==tn.npar and set(GRID)==set(robust.OPTIONS)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assets(dom):
    inputs=[OUT/f'arr_{dom}_base_6_2.25.npz']
    for i in TRAIN[dom]:
        inputs.extend([OUT/f'tan_{dom}{i}_anchor_6.npy',OUT/f'tan_{dom}{i}_base_6.npy'])
    for q in GRID:
        inputs.extend([OUT/f'per_{dom}_{q}.npy',OUT/f'per_{dom}_{q}.json'])
    return {p.name:digest(p) for p in inputs}


def selection(dom):
    # Pair by record and verify the nuisance conditions explicitly. No ordering
    # assumption about CSV rows. Do not access the final experiment results.
    with (OUT/'robval.csv').open(encoding='utf-8-sig',newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['domain']==dom]
    records=[f'{dom}{i:02}' for i in VALID[dom]]
    groups={}
    for row in rows:
        k=(row['name'],row['mode'])
        assert k not in groups and row['name'] in records
        assert int(row['start'])==410 and int(row['sec'])==65
        assert row['scenario']=='base' and int(row['fail'])==0
        assert np.isfinite([float(row['pos']),float(row['acc'])]).all()
        groups[k]=row
    assert set(groups)==set(product(records,GRID+['mimo','main']))
    ranking=[]
    for q in GRID:
        winning=[]
        accel=[]
        for rec in records:
            r=groups[rec,q]
            b=groups[rec,'mimo']
            assert all(r[k]==b[k] for k in ('seed','scenario','start','sec','profile','length','interp','level'))
            if float(r['pos'])<=float(b['pos']) and float(r['acc'])<float(b['acc']):
                winning.append(rec)
            accel.append(float(r['acc']))
        ranking.append(dict(mode=q,win_count=len(winning),records=winning,
                            mean_acceleration=float(sum(accel)/len(accel))))
    key=lambda row:(-row['win_count'],row['mean_acceleration'])
    ranking.sort(key=key)
    assert key(ranking[0])<key(ranking[1])
    assert ranking[0]['mode']==extension.strict[dom]
    return dict(domain=dom,window_seconds=[410,475],record_count=len(records),
                selected=ranking[0]['mode'],ranking=ranking)


def raw_features(m):
    # Independent bin-by-bin aggregation. The first available sample pads the past.
    ix=np.arange(len(m))
    out=[]
    for a,b in zip(STEPS[:-1],STEPS[1:]):
        out.append(sum((m[np.maximum(ix-lag,0)]-m)*SCALE for lag in range(a+1,b+1))/(b-a))
    return np.stack(out,axis=-1).reshape(len(m),48)


def anchor_inputs(dom):
    # Rebuild the shared MIMO anchor regression and drift quadratic from samples.
    B=arrival.get(dom)['B']
    XX=np.zeros((48,48))
    XY=np.zeros((48,12))
    total=0
    cov=[]
    gap=0.
    for i in TRAIN[dom]:
        y,m,*_=policy.data(f'{dom}{i:02}',70,210,3170+i)
        F=raw_features(m)
        gap=max(gap,float(np.max(abs(F-tn.feature(m)))))
        cov.append((F[100:].T@F[100:])/len(F[100:]))
        t=np.arange(55,len(m)-10)
        v=arrival.pred(m,B)[t,1:5]
        labels=np.column_stack([(y[t+h]-v[:,h-2])*SCALE for h in range(2,6)])
        XX+=F[t].T@F[t]
        XY+=F[t].T@labels
        total+=len(t)
    reconstructed=np.linalg.solve(XX+total*1.e-7*np.eye(48),XY).T.ravel()
    fitted=tn.predictive_fit(dom)
    assert fitted[-1]==1.
    anchor_gap=float(np.max(abs(reconstructed-fitted[:-1])))
    drift=np.kron(np.eye(12),np.mean(cov,axis=0))
    drift_gap=float(np.max(abs(tn.drift(dom)-drift)))
    assert gap<1.e-13 and anchor_gap<1.e-8 and drift_gap<1.e-13
    return fitted,drift,dict(samples=total,max_feature_gap=gap,
                         max_anchor_coefficient_gap=anchor_gap,max_drift_gap=drift_gap)


def solution(M):
    M=(M+M.T)/2.
    x=np.linalg.solve(M[:-1,:-1],-M[:-1,-1])
    return np.r_[x,1.]


def qform(M,t):
    return (t@M)@t


def certificate(dom,selected):
    M=np.stack([np.load(OUT/f'tan_{dom}{i}_anchor_6.npy') for i in TRAIN[dom]])
    P,A,O=M[:,0],M[:,1],M[:,2]
    assert np.min(M[:,:,-1,-1])>0
    center,drift,meta=anchor_inputs(dom)
    records=[f'{dom}{i:02}' for i in TRAIN[dom]]
    table=[]
    for tag in GRID:
        eta,trust,w=map(float,tag.split('_')[1:])
        saved=np.load(OUT/f'per_{dom}_{tag}.npy')
        report=json.loads((OUT/f'per_{dom}_{tag}.json').read_text(encoding='utf-8'))
        assert report['domain']==dom and (eta,trust,w)==(report['eta'],report['trust'],report['w'])
        assert saved.shape==(N+1,) and saved[-1]==1.
        # The exported coefficients are absolute. The training Grams are local
        # to the MIMO trajectory, so subtract the anchor ONLY in free coordinates.
        t=np.r_[saved[:-1]-center[:-1],1.]
        assert abs(np.linalg.norm(t[:-1])-report['norm'])<1.e-12
        penalty=trust*drift+1.e-6*np.eye(N)
        energy=float(t[:-1]@penalty@t[:-1])
        rawP=qform(P,t)/P[:,-1,-1]
        rawA=qform(A,t)/A[:,-1,-1]
        rawO=qform(O,t)/O[:,-1,-1]
        losses=rawP-1.+energy/P[:,-1,-1]
        V=[]
        terms=[]
        for p,a,o in zip(P,A,O):
            u=p.copy()
            u[:-1,:-1]+=penalty
            u/=p[-1,-1]
            u[-1,-1]-=1
            V.append(u)
            terms.append(a/a[-1,-1]+w*o/o[-1,-1])
        V=np.stack(V)
        obj=np.mean(terms,axis=0)
        a=np.asarray(report['stage1'])
        b=np.asarray(report['stage2'])
        assert abs(a.sum()-1.)<1.e-10 and np.min(a)>=0 and np.min(b)>=0
        a=a/a.sum()
        # Independently form a dual lower bound and a feasible primal upper
        # bound for the minimax first stage. No calls to robust_fit or train.
        S1=sum(z*v for z,v in zip(a,V))
        t0=solution(S1)
        dual1=float(qform(S1,t0))
        upper1=float(max(qform(V,t0)))
        m=report['m']
        ceiling=report['ceiling']
        assert abs(upper1-m)<1.e-9 and upper1<0.
        assert abs(ceiling-(1.-eta)*m)<1.e-14
        assert abs(ceiling-(1.-eta)*upper1)<1.e-9
        S2=obj+sum(z*v for z,v in zip(b,V))
        t2=solution(S2)
        dual2=float(qform(S2,t2)-ceiling*b.sum())
        primal2=float(np.mean(rawA+w*rawO))
        gap1=upper1-dual1
        gap2=primal2-dual2
        assert -1.e-10<=gap1 and -1.e-10<=gap2
        assert abs(gap1-report['stage1_gap'])<1.e-9 and abs(gap2-report['stage2_gap'])<1.e-9
        np.testing.assert_allclose(qform(V,t),losses,atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(losses,report['loss'],atol=1.e-10,rtol=0.)
        np.testing.assert_allclose(100*(np.sqrt(rawP)-1.),report['pos_pct'],atol=1.e-8,rtol=0.)
        np.testing.assert_allclose(100*(np.sqrt(rawA)-1.),report['acc_pct'],atol=1.e-8,rtol=0.)
        assert np.all(losses<=ceiling+1.e-9) and np.all(rawP<1.)
        # Check the actual saved point, including the segment repair if needed.
        vmax=float(max(qform(V,t2)))
        alpha=1. if vmax<=ceiling else (ceiling-upper1)/(vmax-upper1)
        recon=alpha*t2+(1-alpha)*t0
        reconstruction_error=float(np.max(abs(t-recon)))
        assert reconstruction_error<1.e-8
        detail=[dict(record=name,position_ratio_squared=float(rawP[j]),
                     regularizer_over_anchor_position=float(energy/P[j,-1,-1]),
                     loss=float(losses[j]),slack=float(ceiling-losses[j]),
                     position_pct_change=float(100*(np.sqrt(rawP[j])-1.)),
                     acceleration_pct_change=float(100*(np.sqrt(rawA[j])-1.)))
                     for j,name in enumerate(records)]
        table.append(dict(mode=tag,selected=tag==selected,m=upper1,ceiling=ceiling,
                          first_dual=dual1,first_gap=gap1,second_dual=dual2,
                          second_cost=primal2,second_gap=gap2,
                          min_slack=float(min(ceiling-losses)),regularization=energy,
                          reconstructed_alpha=alpha,max_coefficient_gap=reconstruction_error,
                          constraints=detail))
    return dict(domain=dom,mimo=meta,options=table)


def outputs(y,x):
    tip=geo.evaluate(y,x,6.)[0][100:]
    V=(geo.hull(y)[1]@geo.fk(x)[1])[100:]
    skew=.5*(V-V.swapaxes(-1,-2))
    return (tip,np.diff(tip,2,axis=0),skew[:,[2,0,1],[1,2,0]])


def check_anchor(pair):
    # Rebuild the selected surrogate in the time domain. Differentiate the
    # nonlinear FK numerically along X times the selected correction.
    dom,i=pair
    tag=extension.strict[dom]
    M=np.load(OUT/f'tan_{dom}{i}_anchor_6.npy')
    t=np.load(OUT/f'per_{dom}_{tag}.npy')
    t[:-1]-=tn.predictive_fit(dom)[:-1]
    y=policy.data(f'{dom}{i:02}',70,210,3170+i)[0]
    X,x,*_=tn.tangent(dom,i,70,210,prof='anchor',smoke=True)
    shift=X@t[:-1]
    eps=1.e-3
    center=outputs(y,x)
    plus=outputs(y,x+eps*shift)
    minus=outputs(y,x-eps*shift)
    vals=np.array([np.sum((e+(p-m)/(2*eps))**2)/len(center[0])
                 for e,p,m in zip(center,plus,minus)])
    refs=np.array([np.sum(e**2)/len(center[0]) for e in center])
    ebase=float(np.max(abs(refs/M[:,-1,-1]-1.)))
    epred=float(np.max(abs(vals/qform(M,t)-1.)))
    assert ebase<1.e-9 and epred<1.e-5
    return dict(record=f'{dom}{i:02}',mode=tag,steps=len(y)-1,
                max_anchor_relative_error=ebase,max_surrogate_relative_error=epred)


def prefix(dom):
    tag=extension.strict[dom]
    name=f'{dom}01'
    modes=['main',tag]
    y,m,_,_,_,noise=policy.data(name,70,210,3171)
    n=320
    # Truncate BOTH already generated noise streams, without restarting the RNG.
    def run(count,change_from=None):
        mm=m[:count].copy()
        nn=noise[:count].copy()
        if change_from is not None:
            mm[change_from:]+=[.015,.003,-.002]
            nn[change_from:]+=.0003
        rr=geo.references(mm,6.)[0]
        data=(y[:count],mm,rr,*policy.features(mm,rr),nn)
        called=[]
        opt=reach.optimize
        def capture(d,b,ell,T,W,r,noise,*args,**kw):
            x,c,diag,box=opt(d,b,ell,T,W,r,noise,*args,**kw)
            assert not box.fails
            called.append(dict(reference=ell,position_map=T,orientation_map=W,
                               state=x,command=c[:-1],diagnostics=diag[:-1]))
            return x,c,diag,box
        with patch.object(experiment,'data',return_value=data), patch.object(reach,'optimize',capture):
            results=experiment.test((name,70,count/20,3171,'base',modes,{}))
        assert len(called)==2 and [q['mode'] for q in results]==modes
        return dict(zip(modes,called))
    full=run(n)
    checks=[]
    for cut in (147,229):
        short=run(cut)
        altered=run(n,cut)
        for q in modes:
            # Last stored command is padding. A cut-sample run issues cut-1
            # commands, and a future edit at index cut cannot affect command cut-1.
            gaps={k:float(np.max(abs(v-full[q][k][:len(v)]))) for k,v in short[q].items()}
            edit={k:float(np.max(abs(v[:cut]-full[q][k][:cut]))) for k,v in altered[q].items()}
            future=float(np.max(abs(altered[q]['command'][cut:]-full[q]['command'][cut:])))
            assert max(gaps.values())<1.e-9 and max(edit.values())<1.e-9 and future>1.e-6
            checks.append(dict(record=name,mode=q,samples=n,cut=cut,issued_commands=cut-1,
                               truncation=gaps,changed_suffix=edit,max_later_command_change=future))
    return checks


if __name__=='__main__':
    files=['control.py','arrival.py','geometry.py','policy.py','reach.py','tangent.py',
           'experiment.py','robust.py','extension.py']
    hashes={p:digest(HERE.parent/'src'/p) for p in files}
    inputs={d:assets(d) for d in 'GH'}
    lock=[selection(d) for d in 'GH']
    extension.check_lock()
    print('validation',[(q['selected'],q['ranking'][0]) for q in lock],flush=True)
    certs=[certificate(d,extension.strict[d]) for d in 'GH']
    print('minimum proxy slack',min(q['min_slack'] for d in certs for q in d['options']),flush=True)
    prefixes=[r for d in 'GH' for r in prefix(d)]
    print('prefixes',len(prefixes),max(max(q['truncation'].values()) for q in prefixes),flush=True)
    with ProcessPoolExecutor(3) as pool:
        anchors=list(pool.map(check_anchor,[(d,i) for d in 'GH' for i in TRAIN[d]]))
    print('time-domain checks',len(anchors),max(q['max_surrogate_relative_error'] for q in anchors))
    assert hashes=={p:digest(HERE.parent/'src'/p) for p in files}
    result=dict(source=hashes,validation_csv=digest(OUT/'robval.csv'),training_assets=inputs,
                scope='Reconstructed input streams only. Calibration proxies, not held-out improvements.',
                selection=lock,certificates=certs,anchor_trajectories=anchors,prefixes=prefixes)
    (HERE/'extension_checks.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
