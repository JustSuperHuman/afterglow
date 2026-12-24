"""Correct pre-existing body collisions on the welded dance mesh and fit the foot last."""
from functools import lru_cache
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from studio import Model,PAIR,step
from collision import Surface

@lru_cache(maxsize=1)
def template():
    ms=Model('ms-color',weld=False)
    return [(ms.P[ms.slice(i)].copy(),ms.g.accessor(ms.ps[i]['attributes']['TEXCOORD_0'])) for i in (3,4)]

def fit_feet(a):
    # Both characters share the original CC4 leg and nail UV layout. Use the
    # undistorted toe spacing as a last, scaled to his foot length, width and sole.
    delta=np.zeros_like(a.P)
    if a.who=='ms-color':return delta[a.first]
    for i,(base,uv) in zip((3,4),template()):
        sl=a.slice(i)
        assert np.array_equal(a.g.accessor(a.ps[i]['attributes']['TEXCOORD_0']),uv)
        p=a.P[sl]
        # Blend from midfoot, before any individual digits separate. Keep ankle pivot fixed.
        t=step((p[:,2]-.068)/.084)*step((.105-p[:,1])/.043)
        target=base.copy()
        direction=np.sign(base[:,0])
        left=direction>0
        target[:,0]=(base[:,0]-direction*.087)*.967+np.where(left,.083,-.087)
        target[:,2]=.161+(base[:,2]-.205)*1.019
        target[:,1]=(base[:,1]+.0055)*1.07+np.where(left,-.0010,-.0003)
        delta[sl]=(target-p)*t[:,None]
    return delta[a.first]

def thighs(a,p):
    delta=np.zeros_like(p)
    if a.who!='ms-color':return delta
    x,y,z=p.T
    influence={s:np.isin(a.J[a.first],[i for i,b in enumerate(a.joints) if f'_{s}_Thigh' in b]) for s in ('L','R')}
    wt=((influence['L'].astype(float)-influence['R'])*a.W[a.first]).sum(1)
    env=np.exp(-((y-.786)/.063)**2-((z-.061)/.066)**2)
    delta[:,0]=np.sign(wt)*step(abs(wt)/.48)*env*.0039*step((.046-abs(x))/.040)
    return delta


def torso_sets(a):
    x,y,z=a.p.T
    return {
      'torso':(y>.657)&(y<1.178)&(abs(x)<.156),
      'toes':(y<.093)&(z>.068),
      'thumbs':(abs(x)>.67)&(y>1.26)
    }

def fair(a,p,verbose=False):
    # Local implicit smoothing in a narrow geodesic collar around crossed
    # triangles. Do not project one anatomical component onto its neighbour.
    dirty=np.zeros(len(p),bool)
    sites=torso_sets(a)
    for label,on in sites.items():
        select=on&(a.first<a.offsets[4])
        f=a.f[select[a.f].all(1)]
        surf=Surface(p,f)
        base=p.copy()
        for iteration in range(15):
            hit,face=surf.pairs(p)
            if verbose:print(a.who,label,iteration,len(hit),flush=True)
            if not len(hit):break
            idx=np.unique(np.r_[hit.ravel(),face.ravel()])
            field=np.zeros(len(p))
            field[idx]=1
            for v in ([1,.97,.92,.84,.74,.62,.46,.32,.20,.1,.04,.015] if label=='toes' else [.94,.81,.64,.43,.23,.09,.027]):
                block=np.unique(a.edges[(field[a.edges]>0).any(1)])
                field[block]=np.maximum(v,field[block])
            field[~select]=0.
            ids=np.flatnonzero(field>0)
            active=np.nonzero((field[a.edges]>0).any(1))[0]
            l,r=a.edges[active].T
            val=1./np.maximum(a.length[active],.0003)
            if iteration>=5 or label=='toes':
                val[:]=1.
            M=sparse.csr_matrix((val,(l,r)),shape=(len(p),len(p)))
            M=(M+M.T).tocsr()[ids]
            M=sparse.diags(1/np.maximum(M.sum(1).A1,1.e-7))@M
            D=sparse.diags(field[ids]*{'torso':2.2,'thumbs':1.35,'toes':4.5}[label])
            lhs=sparse.eye(len(ids))+D@(sparse.eye(len(ids))-M[:,ids])
            move=spsolve(lhs.tocsc(),D@(M@p-p[ids]))
            p[ids]+=move
            dirty[ids]=True
        if verbose:
            print(label,'peak mm',np.round(np.linalg.norm(p-base,axis=1).max()*1000,3))
    return dirty

def rest_positions(a,delta,verbose=False):
    p=a.p+delta+fit_feet(a)
    p+=thighs(a,p)
    fair(a,p,verbose)
    for side,sign in [('Left',1),('Right',-1)]:
        pivot=a.head(side+'HandThumb2')
        scale=np.linalg.norm(pivot-a.head(side+'HandThumb3'))/.032
        x,y,z=((p-pivot)*1000/scale).T
        # Open up the pinched web without shifting the fingertip or nail bed.
        u=sign*x-10.
        v=z+16.
        reach=np.exp(-((u-5)/34)**2-((y+1)/19)**2-(v/24)**2)
        p[:,2]+=.0019*scale*reach*np.tanh(v/5.)
    # Very deep folds on a handful of the original skin loops crossed as
    # soon as the abdomen flexed. Keep the dimple and its textured rim while
    # increasing the clearance between the opposing walls of the recess.
    x,y,z=p.T
    male=a.who=='mr-color'
    focus=step((.021-np.hypot(x,y-(1.099 if male else 1.073)))/.013)*step((z-.105)/.027)
    if male:
        focus+=.52*step((.015-np.hypot(abs(x)-.118,y-1.303))/.009)*step((z-.120)/.027)
    on=focus>.00001
    i,j=a.edges[on[a.edges].any(1)].T
    M=sparse.csr_matrix((np.ones(len(i)),(i,j)),shape=(len(p),len(p)))
    M=(M+M.T).tocsr()[on]
    M=sparse.diags(1/np.maximum(M.sum(1).A1,1.e-6))@M
    for _ in range(18):
        p[on]+=.64*focus[on,None]*(M@p-p[on])
    return p

if __name__=='__main__':
    from center import center_field
    for who in PAIR:
        a=Model(who)
        p=rest_positions(a,center_field(a),True)
        n=a.offsets[4]
        for zone,sel in torso_sets(a).items():
            if zone!='toes':continue
            for layer in ['skin','nail','both']:
                subset=sel&((a.first<n) if layer=='skin' else ((a.first>=n) if layer=='nail' else True))
                f=a.f[subset[a.f].all(1)];surface=Surface(p,f)
                print('crossings',zone,layer,len(surface.pairs(p)[0]),flush=True)
        for sign in [1,-1]:
            foot=p[(p[:,0]*sign>0)&(p[:,1]<.08)]
            print(sign,'height front/heel mm',np.round([foot[foot[:,2]>.124,1].min()*1000,foot[foot[:,2]<.068,1].min()*1000],3))

