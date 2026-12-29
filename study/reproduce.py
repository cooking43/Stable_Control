"""Reproduce the public control benchmark. Launch from the repository root."""
from pathlib import Path
import os,sys,subprocess,csv,math
HERE=Path(__file__).resolve().parent
TOP=HERE.parent
OUT=HERE/'result'
env=os.environ.copy()
env.update(PYTHONUTF8='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
def py(script,*args):
    print('Running',script,*args,flush=True)
    subprocess.run([sys.executable,'-B','-X','utf8',str(HERE/script),*args],cwd=TOP,check=True,env=env)
def audit():
    for mode,n in dict(compare=308,repeat=168,ablate=280,stress=351,new_windows=252,challenge_test=168,challenge_new=168).items():
        table=list(csv.DictReader((OUT/(mode+'.csv')).open(encoding='utf-8-sig')))
        assert len(table)==n
        for r in table:
            L,V={'tight':(.38,.45),'wide':(.65,1.2)}.get(r['scenario'],(.60,.9))
            assert int(r['fail'])==0 and math.isfinite(float(r['acc']))
            assert max(float(r[k]) for k in ('stroke','cmd'))<=L+1.e-7
            assert max(float(r[k]) for k in ('speed','cspeed'))<=V+1.e-6
    for k,tag,win,acc in [('paired_summary',None,(5,7),(-5.44095,-8.61038)),('new_summary','strict',(7,20),(-1.63757,-2.87102))]:
        rows=list(csv.DictReader((OUT/(k+'.csv')).open(encoding='utf-8-sig')))
        for ix,d in enumerate('GH'):
            f={s['metric']:s for s in rows if s.get('method')==tag and s.get('group',s.get('domain'))==d}
            assert int(f['pos'].get('joint',f['pos'].get('both')))==win[ix]
            assert float(f['pos']['pct'])<=0 and abs(float(f['acc']['pct'])-acc[ix])<.01
    assert len(list(csv.DictReader((HERE/'literature/baselines.tsv').open(encoding='utf-8-sig'),delimiter='\t')))==27
    py('proof/verify_micro.py')
    print('Counts, solver status, input limits and reported RMS changes verified.')
if __name__=='__main__':
    if not __debug__ or os.getenv('PYTHONOPTIMIZE'):
        raise SystemExit("Assertions are required. Turn off Python optimization for this benchmark.")
    OUT.mkdir(exist_ok=True);(HERE/'figs').mkdir(exist_ok=True)
    steps=['data','train','validation','experiments','checks','figures','audit']
    tasks=sys.argv[1:] or ['audit']
    if tasks==['all']:tasks=steps
    for stage in tasks:
        if stage=='data':
            py('data/prepare.py');py('data/audit.py')
        elif stage=='train':
            py('src/arrival.py','G','H')
            py('src/tangent.py','base','unconstr','anchor')
            py('src/robust.py')
            py('src/online.py','export')
        elif stage=='validation':
            py('src/published.py','check');py('src/published.py','tune')
            for q in ('validate','extra','fine','robval'):py('src/experiment.py',q)
        elif stage=='experiments':
            py('src/formal.py','compare','repeat','ablate','stress')
            py('src/challenge.py','all')
            py('src/extension.py');py('src/new_challenge.py')
            py('src/intersample.py')
            py('src/hold.py');py('src/holdcheck.py')
            py('src/lifted.py')
            py('src/tunehold.py','val');py('src/tunehold.py','test')
            py('src/micro.py','check');py('src/micro.py','train');py('src/micro.py','test')
            for p in ['confirm','live_micro','dense_match','high_ablation','micro_noise','coarse_loss',
                      'micro_mismatch','refine','continuous']:py('src/'+p+'.py')
        elif stage=='checks':
            for p in ['check','check_reach','check_tangent','check_extension']:py('proof/'+p+'.py')
            py('src/audit_geometry.py','--self-test');py('src/audit_geometry.py')
        elif stage=='figures':
            for p in ['drawing','report','diagnostics','extrastats','multireport','endfigs']:py('src/'+p+'.py')
        elif stage=='audit':audit()
        else:raise SystemExit('Expected all or one or more of '+', '.join(steps))
