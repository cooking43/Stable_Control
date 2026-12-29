from experiment import *
G=[f'G{i:02}' for i in range(1,8)]
H=[f'H{i:02}' for i in range(1,22)]
BASE=['mimo','nominal','main']
MATRIX=BASE+['pub_vpid','pub_ladrc','prev:.55:1','online:0.01','X_K2_0.15_0.001_1','X_K3_0.15_0.001_1','X_world_0.15_0.001_1','C_0_0_0.001_1']
ABL=['main','nominal','mimo','position','noAct','noTrust','diag','loose','noGuard','A_0_0.085_0.001_0.03']
def jobs(task):
    out=[]
    for ix,key in enumerate(G+H):
        seed=12131+ix
        if task=='compare':
            out.append((key,500,125,seed,'base',MATRIX,{'trace':BASE}))
        if task=='repeat':
            for j in range(2):
                out.append((key,675,125,seed+200+j*200,'base',BASE,{}))
        if task=='ablate':
            out.append((key,500,65,seed,'base',ABL,{}))
        if task=='stress' and key in G+['H01','H05','H09','H13','H17','H21']:
            for s,ex in [('tight',{}),('wide',{}),('mismatch',{}),('base',{'level':0.}),('base',{'level':2.}),
                ('base',{'profile':'reverse'}),('base',{'profile':'sync'}),('base',{'interp':'raw'}),('base',{'length':9.})]:
                out.append((key,500,65,seed,s,BASE,ex))
    return out
if __name__=='__main__':
    for q in sys.argv[1:]:
        run(q,jobs(q),12)
