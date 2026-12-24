"""Fit the reachable shoulder space to sampled upper-arm and torso surfaces.
All results are measured in the moving thorax frame, in millimetres.
"""
from pressure import *
from scipy.stats import qmc
from batched_response import coefficients
from motion import synthetic
from closest import evaluate

def train_poses(a,order,seed):
    x=qmc.Sobol(16,scramble=True,seed=seed).random_base2(order).T
    local={}
    for side,s,B in zip(SIDES,[1.,-1.],[0,8]):
        def angle(i,lo,hi):return np.radians(lo+(hi-lo)*x[B+i])
        z=np.array([0.,0.,1.]);y=np.array([0.,-s,0.])
        g=angle(0,-20.,29.)
        c=orient(y,g)@orient(z,angle(1,-11.,17.)*s)
        local[side+'Shoulder']=c
        # Cross-body reaches, arms near the ribs, and reaching behind the hips.
        pose=x[B+2]
        elev=angle(3,-1.,1.)
        high=np.where(pose<.43,-77+11*elev,-18+52*elev)
        around=np.where(pose<.43,-62+168*x[B+4],np.where(pose<.895,62+62*x[B+4],-26-74*x[B+4]))
        r=orient(y,np.radians(around))@orient(z,np.radians(high)*s)
        r=r@orient(a.axis(side+'Arm',side+'ForeArm'),angle(5,-65,49)*s)
        local[side+'Arm']=c.swapaxes(-1,-2)@r
        local[side+'ForeArm']=orient(y,angle(6,0.,131.))@orient(a.axis(side+'ForeArm',side+'Hand'),angle(7,-34.,49.)*s)
    m=synthetic(a,local)
    m=helper_rotations(a,m,a.profile)
    return m.astype('f'),coefficients(a,m,13).astype('f')

def frames(a,side,m):
    C=m[:,a.idx['Spine2']]
    t=np.linalg.inv(C)
    def pt(b):
        i=a.idx[side+b]
        return position(t@m[:,i],a.jp[i])
    v=np.array([1. if side=='Left' else -1.,1.,1.])
    anchor=np.array([0.,a.hh,0.])
    O,A,E,H=[1000.*v*(pt(b)-anchor)for b in ('Shoulder','Arm','ForeArm','Hand')]
    R=relative(m,a.idx[side+'Arm'],a.idx['Spine2'])
    return dict(O=O,A=A,E=E,H=H,D=norm(E-A),Y=R[:,:,1]*v,Z=R[:,:,2]*v)

def measure(a,side,m,w,skip=1,step=26):
    sign=1. if side=='Left'else -1.
    ids,f=whole(a,'Shoulder',side)
    u=a.p[ids,0]*sign
    station=sign*a.head(side+'Arm')[0]
    # No faces of the deltoid or medial axillary edge on the torso proxy.
    trunk=(u<station-.019)
    wall=Surface(a.p[ids],f[trunk[f].all(1)])
    surface=Surface(a.p[ids],f)
    probe=np.where((u>station+.035)&(u<a.elbow+.008))[0][::skip]
    skin=Skin(a,ids,normals=False)
    raw=1000.*a.p[ids]
    result=[]
    for j in range(0,len(m),step):
        sel=slice(j,j+step)
        q=1000.*to_np(skin.evaluate(m[sel],w[sel],False)[0])
        counts,index=record(q,surface.edges,surface.f,surface.nodes,2400)
        values=evaluate(q,wall.f,wall.nodes,q[:,probe])
        for i,n in enumerate(counts):
            gap=values[i,:,0]
            direction=values[i,:,1:]
            long=total=0
            if n:
                if n>2400:e,t=surface.pairs(q[i])
                else:
                    I,J=index[i,:n].T
                    e,t=surface.edges[I],surface.f[J]
                sep=np.linalg.norm(raw[e].mean(1)-raw[t].mean(1),axis=1)
                long=int((sep>118.).sum())
                total=int(n)
            # A cut through a continuous patch is not a sealed solid.
            # Reject false inside tests on that artificial rim.
            d=gap.copy() if long else np.abs(gap)
            if long:
                from scipy.spatial import cKDTree
                use=np.where(d<0.)[0]
                pts=q[i,probe[use]]-gap[use,None]*direction[use]
                tree=cKDTree(q[i,trunk])
                K=np.flatnonzero(trunk)[tree.query(pts)[1]]
                bad=(u[K]>station-.024)|(u[K]<-.102)|(a.p[ids[K],1]<a.hh-.363)
                d[use[bad]]=np.abs(d[use[bad]])
            k=d.argmin()
            # Correct sign for a shingled opening near the edge of the armpit.
            mind=min(0.,d[k]) if long else d[k]
            dist=u[probe]-station
            bands=[d[(dist>=x)&(dist<y)].min(initial=500.)for x,y in [(.035,.065),(.065,.105),(.105,.153),(.153,.210),(.210,.35)]]
            result.append([mind,long,total,dist[k]*1000.,*(direction[k]@m[j+i,a.idx['Spine2'],:3,:3]*[sign,1,1]),*bands])
    data=np.asarray(result)
    return dict(gap=data[:,0],hits=data[:,1],count=data[:,2],station=data[:,3],axis=data[:,4:7],bands=data[:,7:])

def gather(opt):
    set_num_threads(opt.threads);torch.set_num_threads(3)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        m,w,labels=bank(a,'palm2')
        num=np.arange(len(labels))
        held=np.array([i for i,s in enumerate(labels)if s.startswith(('secondary/capture','test/holdout','secondary/reaches'))])
        showcase=np.array([i for i,s in enumerate(labels)if s.startswith(('latest96/','palm2/'))])[::6]
        sample=np.r_[held,showcase]
        v,c=train_poses(a,opt.order,opt.seed)
        mm=np.concatenate((m[sample],v))
        ww=np.concatenate((w[sample],c))
        keys=np.r_[sample,-1-np.arange(len(v))]
        for side in SIDES:
            path=W/'metrics'/f'{a.who}-{opt.tag}-{side}-sleeve-{opt.seed}.npz'
            if path.exists():continue
            t=time.monotonic()
            freq=measure(a,side,mm,ww,opt.skip)
            np.savez(path,rows=keys,**frames(a,side,mm),**freq)
            print(a.who,side,'samples',len(mm),'hits',np.count_nonzero(freq['hits']),
             'depth',np.percentile(freq['gap'],[0,5,25,50,90]).round(1),'sec',round(time.monotonic()-t),flush=True)
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--order',type=int,default=11)
    p.add_argument('--skip',type=int,default=2)
    p.add_argument('--seed',type=int,default=5401)
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--threads',type=int,default=7)
    gather(p.parse_args())

