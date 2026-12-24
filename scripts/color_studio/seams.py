"""Preserve inner seams of the athletic shorts as the hip sockets close."""
from webbing import *

def seat(a,span,study,cap='palm2'):
    entries=json.loads((W/'metrics'/f'{a.who}-{study}-{cap}-Pelvis-depth1.json').read_text())
    detail={int(k):v for k,v in entries.items() if v['span']<span}
    p=Patch(a,'Pelvis','')
    closest=cKDTree(p.p)
    q=np.array([v['points']for v in detail.values()]).reshape(-1,3)
    d,v=closest.query(q)
    v=v[d<3.]
    seed=a.first[p.ix[np.unique(v)]]
    material(a,p,seed,19.)
    p.relax=['LeftUpLeg','RightUpLeg','Spine','Spine1','Spine2']
    p.id='InnerSeam'
    return p,detail

def review_seat(a,p,m,w,labels,block=64):
    surf=Surface(p.p,p.faces)
    q=tests(a,None,m,w,p.ix)
    row,v=scan(q,surf,np.arange(len(q)))
    spans=np.linalg.norm(p.p[v[:,:2]].mean(1)-p.p[v[:,2:]].mean(1),axis=1)
    take=spans<15.
    row=row[take];v=v[take]
    unique,count=np.unique(row,return_counts=True)
    table={int(k):int(c)for k,c in zip(unique,count)}
    print(a.who,'local seam',len(unique),len(v),'max',count.max(initial=0),'poses',Counter(labels[i].rsplit('/',1)[0]for i in unique),flush=True)
    return table

def run(opt):
    torch.set_num_threads(3);set_num_threads(5)
    for who in opt.who:
        a,folder=start(who,opt.src,opt.dest)
        m,w,l=bank(a,'palm2')
        M=a.canonical(m,'Hips')
        p,initial=seat(a,opt.span,opt.study)
        opt.pose_weights=np.array([opt.guard if label.startswith(('palm2/','intermediate/','latest96/'))else 1. for label in l])
        old=review_seat(a,p,M,w,l)
        ix=np.array(sorted(initial),int)
        cost=np.array([(1+initial[i]['count'])**.29 for i in ix])
        F=w[ix][:,p.cols].astype(float)
        d=np.full(len(F),200.)
        keys=[]
        for _ in range(min(len(ix),opt.limit)):
            i=np.argmax(cost*d);keys.append(ix[i])
            d=np.minimum(d,((F-F[i])**2).sum(1))
            if d.max()<1.e-8:break
        print(who,'vertices',len(p.p),'keys',len(keys),flush=True)
        with threadpool_limits(limits=1,user_api='blas'):
            stage_patch(a,p,M,w,keys,opt,folder)
        new=review_seat(a,p,M,w,l)
        print('new contact rows',len(set(new)-set(old)),'resolved',len(set(old)-set(new)),flush=True)
        (W/'metrics'/f'{a.who}-{opt.dest}-seams.json').write_text(json.dumps(dict(before=old,after=new)))
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--study',default='skinfine1')
    p.add_argument('--span',type=float,default=11.)
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--limit',type=int,default=38)
    p.add_argument('--stretch',type=float,default=28.)
    p.add_argument('--bend',type=float,default=240.)
    p.add_argument('--tol',type=float,default=.0007)
    p.add_argument('--margin',type=float,default=.16)
    p.add_argument('--maxshift',type=float,default=2.8)
    p.add_argument('--guard',type=float,default=45.)
    p.add_argument('--ridge',type=float,default=.002)
    p.add_argument('--bound',type=float,default=18.)
    p.add_argument('--rounds',type=int,default=6)
    p.add_argument('--iters',type=int,default=315)
    run(p.parse_args())
