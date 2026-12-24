"""For pronounced crossing steps, lead the pelvis behind the trailing foot.
A small pelvis rotation changes hip spacing along the stepping direction.
Recover the original ankle targets without twisting the upper body.
"""
from stance import *

def ramp(y):
    z=y.clip(0.,1.)
    return z*z*(3.-2.*z)
def solve_two(P,h,bias):
    origin,k0,f=P
    a=size(k0-origin);b=size(f-k0)
    u=norm(f-h)
    d=size(f-h)
    v=k0-origin
    # The original knee plane supplies the preferred pole.
    n=norm(v-dot(v,u)[:,None]*u)
    c=(d*d+a*a-b*b)/(2*a*d)
    c=np.clip(c,-.9999,.9999)
    k=h+(a*c)[:,None]*u+(a*np.sqrt(1.-c*c))[:,None]*n
    return k,shortest(v,k-h),shortest(f-k0,f-k)

def lead(a,m,G,limit=.58,depth=110.,gate=18.,free=0.,trace=False):
    Y=a.idx['Hips']
    B=m[:,Y,:3,:3]
    L,R=[joints(a,m,s)[0]for s in SIDES]
    d=multiply(B.transpose(0,2,1),L[2]-R[2])
    rows=np.flatnonzero(d[:,0]<-81.)
    if not len(rows):return m
    g=gaps(a,m[rows],G)[0].min(1)
    amount=(-limit)*np.tanh(d[rows,2]/depth)*ramp((-81.-d[rows,0])/198.)*ramp((-g-4.)/gate)
    # No change if there is no crossing, or the ankle target would slip.
    prop=abs(amount)>.000003
    amount=amount[prop];rows=rows[prop]
    if not len(rows):return m
    raw=position(m[rows,Y],a.jp[Y])*1000.
    axis=B[rows,:,1]
    for i in range(3):
        turn=orient(axis,amount)
        ease=np.ones(len(rows))
        for h,k,f in (L[:,rows],R[:,rows]):
            target=raw+multiply(turn,h-raw)
            extra=size(f-target)-size(f-h)
            budget=np.maximum(0.,size(k-h)+size(f-k)-size(f-h)-1.0)
            ease=np.minimum(ease,1.-ramp((extra-budget+4.)/5.))
        if np.min(ease,initial=1.)>=.99999:break
        amount=amount*np.maximum(.19,ease)
    turn=orient(axis,amount)
    out=m.copy()
    # Pelvis and root follow the same turn. Counter-rotate the spine at
    # its base and translate its chain to preserve direction and length.
    for idx in [Y,*subtree(a,'CC_Base_Pelvis')]:
        out[rows,idx,:3,:3]=turn@m[rows,idx,:3,:3]
        out[rows,idx,:3,3]=raw*.001+multiply(turn,m[rows,idx,:3,3]-raw*.001)
    idx=a.idx['Spine']
    delta=position(out[rows,Y],a.jp[idx])-position(m[rows,Y],a.jp[idx])
    out[rows[:,None],np.array(subtree(a,'Spine')),:3,3]+=delta[:,None]
    for side,S in zip(SIDES,(L,R)):
        i,j=[a.idx[side+n]for n in ('UpLeg','Leg')]
        target=raw+multiply(turn,S[0,rows]-raw)
        k,U,V=solve_two(S[:,rows],target,free)
        for p,u,r in [(i,U,target),(j,V,k)]:
            out[rows,p,:3,:3]=u@m[rows,p,:3,:3]
            out[rows,p,:3,3]=r*.001-out[rows,p,:3,:3]@a.jp[p]
    if trace:print('cross-step rotation',len(rows),np.round(np.rad2deg(amount),1),'clearance change',np.round(g[prop],1),np.round(gaps(a,out[rows],G)[0].min(1),1))
    return out

