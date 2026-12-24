"""Persist a named, reproducible pose sweep for comparison between sculpts."""
from spectrum import *
from film_check import motions

def prepare_stream(a,tag,opt):
    matrix=[];weights=[];names=[]
    def add(m,w,L,start=0,prefix=''):
        matrix.append(m[start:])
        weights.append(w[start:])
        names.extend(prefix+str(n) for n in L[start:])
        print(a.who,tag,len(names),names[-1],flush=True)
    add(*bank(a,'broad1'))
    add(*bank(a,'edgeplay'),start=5503,prefix='edge/')
    for seed,width in ((71363,1.),(882700,.98),(771023,1.)):
        add(*independent(a,12,seed,width),prefix=f'new{seed}/')
    assert len(names)==len(set(names))==32127
    if opt.extended:
        add(*bank(a,'pathTrialJ'),prefix='retarget/')
        L,m,w=motions(a,['stage120'])
        add(m,w,L,prefix='recording/')
    assert len(names)==len(set(names))
    dst=W/'perform'/'battery'/tag
    dst.mkdir(exist_ok=True,parents=True)
    np.savez(dst/(a.who+'-long.npz'),joints=a.joints,keys=a.names,labels=names,mat=np.concatenate(matrix).astype('f'),w=np.concatenate(weights).astype('f'))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--extended',action='store_true')
    p.add_argument('--src',default='exhibit')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    for who in ([opt.who]if opt.who else PAIR):
        actor=ready(who,opt.src)
        prepare_stream(actor,opt.tag,opt)
        del actor
