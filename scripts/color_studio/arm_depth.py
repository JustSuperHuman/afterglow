"""Measure projected diameters and spacing in the elbow's moving bend plane."""
from armhang import *
from section import section
from scipy.spatial import cKDTree
from domain import Patch
from threadpoolctl import threadpool_limits
def run(a,o):
    t=1 if o.side=='Left' else -1
    K=[k.replace('flexion','wide'if a.who==PAIR[1]else 'curl')for k in o.keys]
    M,w=select(a,K,motion=o.motion)
    p=Patch(a,'Elbow',o.side)
    x,y,z=((a.p[p.ix]-a.head(o.side+'ForeArm'))*[t,1,1]*1e3).T
    rest=np.stack([-y,-x,-z],1)
    v=Skin(a,p.ix,normals=False)
    Q=to_np(v.evaluate(M,w,False)[0])*1e3
    j=position(M,a.jp)*1e3
    A,B,H=[j[:,a.idx[o.side+q]] for q in ['Arm','ForeArm','Hand']]
    u=norm(A-B);l=norm(H-B)
    alpha=np.degrees(np.arccos(np.clip(np.sum(-u*l,1),-1,1)))
    fwd=M[:,a.idx[o.side+'Arm'],:3,:3]@np.array([0.,0.,1.])
    across=np.where((alpha<20.)[:,None],norm(np.cross(u,fwd)),norm(np.cross(u,l)))*t
    # lateral width, diameter across the flexors, then spacing across the fold.
    for i,(q,key) in enumerate(zip(Q,K)):
        print(a.who,key,'deg',round(alpha[i],1),'t',o.cuts,flush=True)
        for k,axis,sign in [('arm',u[i],1.),('fore',-l[i],-1.)]:
            xd=across[i]
            z=norm(np.cross(xd,axis))*t
            pts=(q-B[i])@np.stack((xd,axis*sign,z),1)
            values=[]
            for d in o.cuts:
                c=section(pts,p.faces,rest,1,d).reshape(-1,6)
                c=c[(c[:,4]*sign>-4.)&(abs(c[:,4]*sign-d)<91.)]
                if len(c):values.append([np.min(c[:,0]),np.max(c[:,0]),np.min(c[:,2]),np.max(c[:,2]),np.ptp(c[:,0]),np.ptp(c[:,2])])
                else:values.append(np.zeros(6))
            print(k,'width/depth',np.rint(values).astype(int).T[4:].tolist())
            if o.detailed:print(' outline',np.rint(values).astype(int).T[:4].tolist())
        a1=(x<-48.)&(x>-218.)
        a2=(x>45.)&(x<210.)
        d,index=cKDTree(q[a2]).query(q[a1])
        low=d.argmin()
        print('contact',round(d[low],1),rest[a1][low].round().astype(int).tolist(),rest[a2][index[low]].round().astype(int).tolist(),(d<5.).sum())
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('--who',choices=PAIR)
    p.add_argument('--motion',default='staged19');p.add_argument('--side',default='Left')
    p.add_argument('--keys',nargs='+',default=['release/0','flexion/0','flexion/32','flexion/60'])
    p.add_argument('--cuts',nargs='+',type=float,default=[24,40,58,77,96,116,138,164,190,216,240])
    p.add_argument('--detailed',action='store_true')
    opt=p.parse_args();torch.set_num_threads(2);set_num_threads(4)
    with threadpool_limits(limits=1,user_api='blas'):
        for who in ([opt.who] if opt.who else PAIR):run(ready(who,opt.tag),opt)

