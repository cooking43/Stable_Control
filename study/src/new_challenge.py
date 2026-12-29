from challenge import pool_run
from formal import G,H
if __name__=='__main__':
    pool_run('challenge_new',[('new',name,start,n,971317+ix+start*100,[('world',.005),('K2',.005)])
                    for ix,name in enumerate(G+H) for start,n in [(290,50),(630,40),(805,45)]])
