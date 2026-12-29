"""Integrity and statistical-dependence diagnostics, on generated CSVs only."""
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.signal import correlate

base = Path(__file__).resolve().parent
with (base/'index.csv').open(encoding='utf-8') as f:
    index = list(csv.DictReader(f))
assert len(index)==28
stats = []
examples = {}
for r in index:
    name = r['id']
    samples=[]
    for folder,key,field in [('records','native_sha256','n'),('20Hz','replay_sha256','n20')]:
        file=base/folder/(name+'.csv')
        assert sha256(file.read_bytes()).hexdigest()==r[key]
        x=np.loadtxt(file,delimiter=',',skiprows=1)
        assert x.shape==(int(r[field]),4) and np.isfinite(x).all()
        assert x[0,0]==0 and np.all(np.diff(x[:,0])>0)
        if folder=='20Hz': np.testing.assert_allclose(np.diff(x[:,0]),.05,atol=1e-10)
        samples.append(x)
    raw,play=samples
    assert play[-1,0]<=raw[-1,0]
    sd=np.std(raw[:,1:],axis=0)
    np.testing.assert_allclose(sd,[float(r[k]) for k in ('std_z_m','std_roll_rad','std_pitch_rad')])
    delta=100*(np.std(play[:,1:],axis=0)/sd-1)
    stats.append([name,raw[-1,0],np.min(np.diff(raw[:,0])),np.max(np.diff(raw[:,0])),
                  *delta,*np.max(abs(play[:,1:]),axis=0)])
    examples[name]=play[:,1:]

def dump(path,header,rows):
    with (base/path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(header.split())
        writer.writerows(rows)

dump('quality.csv','id raw_end_s min_dt_s max_dt_s std_change_z_pct std_change_roll_pct std_change_pitch_pct absmax_z_m absmax_roll_rad absmax_pitch_rad',stats)
comparisons=[]
for group in ['G','H']:
    ids=sorted(k for k in examples if k.startswith(group))
    subgroup=[r for r in index if r['id'].startswith(group)]
    print(group, len(ids), 'records', sum(int(r['n']) for r in subgroup),
          'raw samples',sum(int(r['n20']) for r in subgroup),'replay samples')
    changes=np.asarray([line[4:7] for line in stats if line[0].startswith(group)])
    print('largest absolute SD change, percent',np.max(abs(changes),axis=0))
    for a,b in combinations(ids,2):
        n=min(len(examples[a]),len(examples[b]))
        x,y=examples[a][:n,0],examples[b][:n,0]
        x=(x-x.mean())/x.std()
        y=(y-y.mean())/y.std()
        # Biased, fixed n denominator. 20 s in either direction on 20 Hz grid.
        c=correlate(x,y,mode='full',method='fft')[n-1-400:n+400]/n
        peak=np.argmax(abs(c))
        comparisons.append([a,b,n,c[400],(peak-400)/20,c[peak],abs(c[peak])])
    print('most similar pair',max((r for r in comparisons if r[0][0]==group),key=lambda r:r[-1]))
dump('dependence.csv','id_a id_b shared_n corr_zero lag_s corr_lag abs_corr_lag',
     sorted(comparisons,key=lambda r:-r[-1]))
