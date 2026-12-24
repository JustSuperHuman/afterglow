"""Compare line stretch and normal orientation over an identical ordered motion set."""
from quality import *
from bend_view import ready
from pose_bank import bank
from film_check import motions
import argparse

def measure(a,tag,opt):
    if opt.direct:
        labels,m,w=motions(a,[opt.movie])
    else:m,w,labels=bank(a,opt.movie)
    if not opt.direct and opt.kind=='other':
        ix=np.flatnonzero([s.startswith(('test/holdout','secondary/'))for s in labels])
    elif not opt.direct and opt.kind=='movie':
        ix=np.flatnonzero([s.startswith(opt.movie+'/') for s in labels])
    else:ix=np.arange(len(m))
    ix=ix[::opt.stride]
    a.m=m[ix];a.coefs=w[ix];a.labels=[labels[i]for i in ix]
    evaluate(a,f'{tag}-{opt.movie}-{opt.kind}-{opt.stride}',bs=12)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tags',nargs='+')
    p.add_argument('--movie',default='palm1')
    p.add_argument('--stride',type=int,default=8)
    p.add_argument('--kind',choices=['all','movie','other'],default='movie')
    p.add_argument('--direct',action='store_true')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(5)
    for tag in opt.tags:
        for who in ([opt.who] if opt.who else PAIR):
            a=ready(who,tag)
            measure(a,tag,opt)
            del a
            torch.cuda.empty_cache()

