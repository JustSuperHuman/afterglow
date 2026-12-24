"""High-density small joint repair on the native rest mesh and pose channels."""
from palms import *
from microdif import material
from hands import joint_ids

def review(a,m,w,rows,side):
    ids,f=whole(a,'Wrist',side)
    surf=Surface(a.p[ids],f)
    q=tests(a,None,m[rows],w[rows],ids)
    r,v=scan(q,surf,np.arange(len(q)))
    ix=ids[v]
    raw=a.first[ix]
    dominant=np.take_along_axis(a.J[raw],np.argmax(a.W[raw],axis=2,keepdims=True),axis=2)[...,0]
    names=[s.replace(side+'Hand','').replace(side,'').replace('CC_Base_'+side[0]+'_','')or'Palm' for s in a.joints]
    cat=[re.sub(r'[0-9]','',n)for n in names]
    labels=np.array(['-'.join(sorted((cat[j],cat[k]))) for j,k in dominant[:,[0,2]]])
    return rows[r],ix,labels

def choose_patch(a,side,keys,points,terms,radius):
    p=Patch(a,'Digits',side)
    w=Patch(a,'Wrist',side)
    # Select from the complete hand, including the creases at the perimeter
    # of the carpus that do not respond to any digit in isolation.
    s=1. if side=='Left'else -1.
    p.mask=np.ones(len(p.mask))
    x=a.p[:,0]
    mask=step((s*x-a.hand+.128)/.054)
    use=(s*x>a.hand-.146)&(a.first<a.offsets[4])&(a.first>=a.offsets[1])
    p.ix=np.flatnonzero(use)
    p.vertices=a.first[p.ix];p.mask=mask[p.ix]
    p.n=len(p.ix);p.p=a.p[p.ix]*1000.
    p.ref=a.N[p.vertices]
    lut=np.full(len(x),-1);lut[p.ix]=np.arange(len(p.ix))
    f=lut[a.f];e=lut[a.edges]
    p.faces=f[(f>=0).all(1)]
    p.edges=e[(e>=0).all(1)]
    p.rest=np.linalg.norm(p.p[p.edges[:,0]]-p.p[p.edges[:,1]],axis=1)
    keep=material(a,p,a.first[np.unique(points)],radius)
    nail=a.p[(a.first>=a.offsets[4])&(a.first<a.offsets[5])]
    d=cKDTree(nail).query(a.p[p.ix])[0]
    p.mask*=step((d-.001)/.0036)
    p.relax=[side+'Hand']+[a.joints[i]for i in joint_ids(a,side).ravel()]
    ok={v['shape']for v in a.features if any(v['joint'].startswith(side+'Hand'+digit)for digit in terms if digit!='Wrist')}
    p.names=[name for name in p.names if name in ok]
    if 'Wrist' in terms:p.names+=w.names
    p.cols=[a.names.index(n)for n in p.names]
    p.id=side+keys
    return p

def run(opt):
    torch.set_num_threads(3);set_num_threads(5)
    zones=[
        ('Crease',['Pinky-Pinky','Ring-Ring'],['Pinky','Ring'],5.5),
        ('Carpus',['Palm-Palm','ForearmTwist-Palm','ForearmTwist-Thumb','Thumb-Thumb','Palm-Thumb'],['Wrist','Thumb'],11.),
        ('Thumb',['Index-Thumb'],['Thumb','Index'],9.5),
        ('Finger',['Middle-Ring','Pinky-Ring','Index-Middle','Index-Palm','Palm-Pinky'],['Index','Middle','Ring','Pinky'],6.5)]
    for who in opt.who:
        a,folder=start(who,opt.src,opt.dest)
        m,w,l=bank(a,'palm2')
        opt.pose_weights=np.array([opt.guard if label.startswith(('palm2/','intermediate/','latest96/'))else 1. for label in l])
        for side in opt.sides:
            f=W/'metrics'/f'{who}-{opt.study}-{side}-palms.json'
            rows=np.array([int(k) for k in json.loads(f.read_text())])
            M=a.canonical(m,side+'ForeArm').astype('f')
            rr,iv,names=review(a,M,w,rows,side)
            x=a.p[iv]*1000.
            for region,keys,digits,rad in zones:
                if opt.parts and region not in opt.parts:continue
                chosen=np.isin(names,keys)
                if not chosen.any():continue
                z=x[chosen]
                gap=np.linalg.norm(z[:,:2].mean(1)-z[:,2:].mean(1),axis=1)
                use=np.unique(rr[chosen])
                print(who,side,region,len(use),'span',np.round(np.percentile(gap,[0,50,100]),1),'centroid',
                      z.mean((0,1)).round(1),flush=True)
                p=choose_patch(a,side,region,iv[chosen],digits,rad)
                F=w[:,p.cols]
                if len(use)>opt.limit:
                    n=np.sqrt(np.bincount(rr[chosen],minlength=len(m))[use])
                    d=np.full(len(use),1.e6);sel=[]
                    for _ in range(opt.limit):
                        i=int(np.argmax(d*(n+.41)))
                        sel.append(i)
                        d=np.minimum(d,np.sum((F[use]-F[use[i]])**2,1))
                        if d.max()<1e-8:break
                    use=use[sel]
                with threadpool_limits(limits=1,user_api='blas'):
                    stage_patch(a,p,M,w,use,opt,folder)
            aft,_,cats=review(a,M,w,rows,side)
            print(who,side,'result',len(np.unique(aft)),Counter(cats.tolist()),flush=True)
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src');p.add_argument('dest')
    p.add_argument('--study',default='skinfine1')
    p.add_argument('--parts',nargs='+')
    p.add_argument('--who',nargs='+',default=PAIR)
    p.add_argument('--sides',nargs='+',default=SIDES)
    p.add_argument('--limit',type=int,default=14)
    p.add_argument('--stretch',type=float,default=16.)
    p.add_argument('--bend',type=float,default=144.)
    p.add_argument('--tol',type=float,default=.0008)
    p.add_argument('--margin',type=float,default=.12)
    p.add_argument('--maxshift',type=float,default=2.3)
    p.add_argument('--guard',type=float,default=30.)
    p.add_argument('--ridge',type=float,default=.00085)
    p.add_argument('--bound',type=float)
    p.add_argument('--rounds',type=int,default=7)
    p.add_argument('--iters',type=int,default=244)
    run(p.parse_args())

