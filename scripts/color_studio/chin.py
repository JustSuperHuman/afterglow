"""Separate the jaw and occiput from the neck during extreme flexion."""
from elastic import *
from collar import Collar,collect,diagnose
from pressure import whole,identify
from film_check import motions

def neck_patch(a,opt):
    p=Collar(a,True)
    p.bones=('Spine2','Neck','Head')
    p.relax=['Neck','Head']
    p.id='Cervical'
    ids,faces=whole(a,'Collar','')
    m=np.zeros(len(a.p))
    m[p.ix]=p.mask
    p.ix=ids;p.n=len(ids)
    p.mask=m[ids]
    p.faces=faces
    p.p=a.p[ids]*1000.
    p.names=[n for n in a.names if n.startswith('ResponseCervical')]
    if opt.combined:
        p.names+=[r['shape'] for r in a.features if 'Shoulder' in r['shape'] and 'gate' not in r]
    p.cols=[a.names.index(n) for n in p.names]
    return p

def run(opt):
    set_num_threads(8);torch.set_num_threads(3)
    a,folder=start(opt.who,opt.src,opt.dest)
    p=neck_patch(a,opt)
    m,w,L=bank(a,opt.cap)
    labels,M,W0=motions(a,[opt.motion])
    opt.pose_weights=np.r_[np.ones(len(m)),np.full(len(M),opt.preserve)]
    data={}
    for name in opt.contacts:
        file=W/'metrics'/f'{a.who}-{name}-{opt.cap}-Collar-depth1.json'
        data.update(json.loads(file.read_text()))
    rows=np.array(sorted(map(int,data)),int)
    with threadpool_limits(limits=1,user_api='blas'):
        stage_patch(a,p,np.concatenate([m,M]),np.concatenate([w,W0]),rows,opt,folder)
    print('remaining contacts',identify(a,'Collar','',m,w,rows,False),flush=True)
    if opt.study:
        m,w,L,_=collect(a,opt)
        diagnose(a,Collar(a,True),m,w,L,opt.dest,opt)
if __name__=='__main__':
    o=argparse.ArgumentParser()
    o.add_argument('src');o.add_argument('dest')
    o.add_argument('--who',default='mr-color',choices=PAIR)
    o.add_argument('--motion',default='stage120')
    o.add_argument('--cap',default='pathTrialJ')
    o.add_argument('--combined',action='store_true')
    o.add_argument('--study',action='store_true')
    o.add_argument('--contacts',nargs='+',required=True)
    for key,val in [('ridge',.0032),('stretch',47.),('bend',1450.),('tol',.001),('margin',.34),('bound',148.),('maxshift',17.),('preserve',16.)]:
        o.add_argument('--'+key,type=float,default=val)
    o.add_argument('--rounds',type=int,default=9)
    o.add_argument('--iters',type=int,default=490)
    run(o.parse_args())

