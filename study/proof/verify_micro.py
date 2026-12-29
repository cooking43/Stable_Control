"""Independent aggregate checks. Only requires the bundled tables, code and weights."""
import csv,json,math,hashlib
from statistics import mean
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
OUT=BASE/'result'
def table(key):
    with (OUT/(key+'.csv')).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def check():
    for name,digest in json.loads((OUT/'confirm_lock.json').read_text()).items():
        folder={'.py':BASE/'src','.npz':BASE/'models','.npy':OUT}[Path(name).suffix]
        assert hashlib.sha256((folder/name).read_bytes()).hexdigest()==digest,name
    for key,count in [('foh_val',130),('foh_test',336),('micro',56),('confirm',432),('high_ablation',168),
                      ('dense_match',1008),('micro_noise',130),('coarse_loss',168)]:
        rows=table(key)
        assert len(rows)==count,(key,len(rows))
        for r in rows:
            assert float(r['speed'])<=.90000001 and float(r['stroke'])<=.60000001
            assert float(r['discrepancy'])<1e-9 and float(r['subpeak'])<=.90000001
            assert all(0<=float(r[k])<math.inf for k in ['pos','acc','tilt','p95','a95'])
            if key=='coarse_loss':
                assert abs(float(r['acc'])**2-float(r['remainder'])**2-float(r['acc20'])**2)<1e-8
    assert all(float(r['smallest_eigenvalue'])>-1e-10 for r in table('coarse_check'))
    for dom in 'GH':
        rr=[r for r in table('foh_val') if r['domain']==dom]
        choices={(float(r['reg']),float(r['tail'])) for r in rr}
        def score(q,k):return mean(float(r[k]) for r in rr if (float(r['reg']),float(r['tail']))==q)
        reg=.001 if dom=='G' else .004
        assert len(choices)==10 and min(choices,key=lambda q:score(q,'pos'))==(reg,.1)
        assert min(choices,key=lambda q:score(q,'pos')+score(q,'acc'))==(.064,.1)
        p=json.loads((OUT/f'micro_{dom}.json').read_text())
        assert max(p['loss'])<=p['ceiling']+1e-9 and max(p['stage1_gap'],p['stage2_gap'])<1e-6
        for final in [False,True]:
            if final:
                raw=[r for r in table('confirm') if r['domain']==dom and float(r['scale'])==1]
                sums=[r for r in table('confirm_summary') if r['domain']==dom and float(r['scale'])==1 and r['mode']=='micro']
            else:
                raw=[r for r in table('foh_test')+table('micro') if r['domain']==dom and r['mode'] in ('micro','mimo') and float(r.get('reg',reg))==reg]
                sums=[r for r in table('micro_summary') if r['group']==dom and r['mode']=='micro']
            assert len(sums)==1
            names=sorted(set(r['name'] for r in raw))
            assert len(names)==(21 if dom=='H' else (6 if final else 7))
            changes={}
            for field in ('pos','acc','tilt','p95','a95'):
                v={}
                for mode in ['mimo','micro']:
                    sub=[r for r in raw if r['mode']==mode]
                    assert all(sum(r['name']==n for r in sub)==2 for n in names)
                    keys={(r['name'],r['start'],r['seed']) for r in sub}
                    if mode=='mimo':base=keys
                    assert keys==base and len(keys)==2*len(names)
                    v[mode]=[mean(float(r[field]) for r in sub if r['name']==n) for n in names]
                pct=100*(mean(v['micro'])/mean(v['mimo'])-1)
                assert abs(float(sums[0][field+'_pct'])-pct)<1e-7
                changes[field]=[n for n,x,y in zip(names,v['micro'],v['mimo']) if x>y]
                if field in ('pos','acc'):
                    expected={('G',True):(-.84245,-9.31766),('G',False):(-.77813,-9.35895),
                              ('H',True):(-2.39050,-7.75142),('H',False):(-2.54578,-7.84001)}
                    assert abs(pct-expected[dom,final][int(field=='acc')])<.01
            assert not changes['acc'] and changes['pos']==(['H09','H18','H21'] if dom=='H' and final else [])
    rows=table('live_micro_check')
    assert len(rows)==4 and sum(map(lambda r:int(r['frames']),rows))==5200
    assert all(float(r['x_max_m'])<1e-7 and int(r['failed'])==0 for r in rows)
    rho=.98
    assert math.exp(-2.5)+(1-math.exp(-2.5))*.20/rho**4<.282<rho
    assert .20+.80*(1-.0225/(20*.38))**10<.977<rho
    rows=table('micro_mismatch')
    assert len(rows)==130 and all(float(r['stroke'])<=.60000001 and float(r['speed'])<=.90000001 for r in rows)
    info=json.loads((OUT/'rate_bound.json').read_text())
    assert info['peak_gain']*info['speed_limit']<.90 and abs(info['speed_limit']-.899)<1e-10
    for name,changes in [('refine',(-8.899,-7.156)),('cap_prefix',(-8.8985,-7.1653)),('cap_final',(-9.3194,-7.7764))]:
        data=table(name)
        final=name=='cap_final'
        assert len(data)==(108 if final else 56)
        suffix='' if final else '_1000'
        speed=max(float(r['speed'+suffix]) for r in data)
        if name=='refine':assert .90<speed<.90082
        else:assert speed<.90
        for dom,expected in zip('GH',changes):
            sub=[r for r in data if r['domain']==dom]
            for field in ['acc','pos']:
                x,y=[mean(float(r[field+suffix]) for r in sub if r['mode']==m) for m in ['mimo','micro']]
                assert y<x
                if field=='acc':assert abs(100*(y/x-1)-expected)<.01
    print('Verified two-pole contraction, energy accounting, locked hashes, physical limits, solver parity, and paired endpoints.')
if __name__=='__main__':check()
