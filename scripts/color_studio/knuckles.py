"""Fit individual fingers through flexion with the wrist and thumb pinned."""
from elastic import *
from hands import joint_ids
from scipy.spatial import cKDTree

def trim(a,p,inside,rings=5):
    mask=inside.copy()
    weight=np.zeros(len(mask))
    for j in range(rings):
        weight[mask]+=1.
        mask[np.unique(a.edges[mask[a.edges].any(1)])]=True
    mask&=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    p.ix=np.where(mask)[0]
    p.mask=step(weight[p.ix]/max(1,rings-1))
    p.n=len(p.ix)
    p.p=a.p[p.ix]*1000.
    lut=np.full(len(mask),-1)
    lut[p.ix]=np.arange(p.n)
    triplets=lut[a.f]
    p.faces=triplets[(triplets>=0).all(1)]

def select(a,digit,side):
    section=Patch(a,'Digits',side)
    hand=side+'Hand'
    section.relax=[hand+digit+str(i)for i in range(1,4)]
    ray=[a.idx[n]for n in section.relax]
    raw=a.first
    amount=((np.isin(a.J[raw],ray))*a.W[raw]).sum(1)
    keep=amount>.12
    trim(a,section,keep)
    # Re-open the whole hand for reference. Opening only one finger drives
    # it through the adjacent closed finger and gives the wrong side of a fold.
    section.relax=[side+'Hand']+[a.joints[i] for i in joint_ids(a,side).ravel()]
    # Treat the nail and the first ring around its rim as rigid.
    nails=a.p[(a.first>=a.offsets[4])&(a.first<a.offsets[5])]
    gap,ix=cKDTree(nails).query(a.p[section.ix])
    section.mask*=step((gap-.0009)/.004)
    basis={k['shape'] for k in a.features if k['joint'].startswith(hand+digit)}
    section.names=[name for name in section.names if name in basis]
    assert section.names
    section.cols=[a.names.index(n)for n in section.names]
    section.id=side+digit
    return section

def trials(opt):
    set_num_threads(5);torch.set_num_threads(3)
    for who in ([opt.who]if opt.who else PAIR):
        a,folder=start(who,opt.src,opt.dest)
        m,w,l=bank(a,'palm2')
        opt.pose_weights=np.array([opt.guard if label.startswith(('palm2/','intermediate/','latest96/'))else 1. for label in l])
        for side in SIDES:
            for digit in opt.digits:
                p=select(a,digit,side)
                surf=Surface(p.p,p.faces)
                # Exclude obsolete pre-grip film performances from the fit.
                selection=np.array([i for i,t in enumerate(l)if t.startswith(('test/holdout/','secondary/capture/'))])
                if opt.study:
                    report=json.loads((W/'metrics'/f'{who}-{opt.study}-{side}-palms.json').read_text())
                    selection=np.array([int(k)for k,v in report.items() if any(digit in h for h in v['groups'])],int)
                    if not len(selection):continue
                M=a.canonical(m,side+'ForeArm').astype('f')
                q=current(a,p,M[selection],w[selection])
                row,iv=scan(q,surf,np.arange(len(q)))
                print(a.who,p.id,p.n,'contacts',len(row),'poses',len(np.unique(row)),flush=True)
                if not len(row):continue
                selected=selection[np.unique(row)]
                if len(selected)>opt.limit:
                    F=w[selected][:,p.cols].astype(float)
                    score=np.sqrt(np.bincount(row)[np.unique(row)])
                    dist=np.full(len(F),1.e4);chosen=[]
                    for j in range(opt.limit):
                        k=int(np.argmax(dist*score))
                        chosen.append(k)
                        dist=np.minimum(dist,((F-F[k])**2).sum(1))
                        if dist.max()<4.e-10:break
                    selected=selected[chosen]
                with threadpool_limits(limits=1,user_api='blas'):
                    stage_patch(a,p,M,w,selected,opt,folder)
                q2=current(a,p,M[selection],w[selection])
                r,_=scan(q2,surf,np.arange(len(q2)))
                print(a.who,p.id,'remaining',len(r),len(np.unique(r)),'peak mm',np.linalg.norm(q-q2,axis=2).max(),flush=True)
        del a,m,w
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src')
    p.add_argument('dest')
    p.add_argument('--study')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--digits',nargs='+',default=['Pinky','Ring','Thumb'])
    p.add_argument('--margin',type=float,default=.16)
    p.add_argument('--limit',type=int,default=16)
    p.add_argument('--guard',type=float,default=12.)
    p.add_argument('--maxshift',type=float,default=2.8)
    p.add_argument('--ridge',type=float,default=.00012)
    p.add_argument('--tol',type=float,default=.00078)
    p.add_argument('--stretch',type=float,default=13.)
    p.add_argument('--bend',type=float,default=115.)
    p.add_argument('--iters',type=int,default=235)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--bound',type=float)
    trials(p.parse_args())
