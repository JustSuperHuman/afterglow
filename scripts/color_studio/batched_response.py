"""Vectorized evaluation of the real response layers for high-density posing."""
import numpy as np
from studio import norm,relative,position,SIDES,hip_air,knee_pressure

def linear(stops, x, bind=True):
    # Interpolate between the two adjacent keyed angles. The bind sample is
    # the all-zero vector. Arrays are small, so interp is faster and clearer.
    z=len(stops)
    t=np.r_[stops,0.] if bind else np.asarray(stops)
    order=np.argsort(t)
    A=np.eye(len(t))[order,:z]
    return np.column_stack([np.interp(x,t[order],k)for k in A.T])

def coefficients(a,mat,check=0):
    x=np.asarray(mat,dtype=np.float64)
    if len(x)>3072:
        return np.concatenate([coefficients(a,x[i:i+3072],check if i==0 else 0)for i in range(0,len(x),3072)])
    n=len(x)
    ids={s.lower():i for i,s in enumerate(a.joints)}
    numeric={s:i for i,s in enumerate(a.names)}
    result=np.zeros((n,len(a.names)),float)
    chest=np.linalg.inv(x[:,ids['spine2']])
    world=position(x,a.jp)
    T=chest[:,:3,:3]
    up=norm(a.jp[ids['neck']]-a.jp[ids['spine1']])
    def keys(rows,x,field):
        if len(rows):
            result[:,[numeric[t['shape']]for t in rows]]=linear([t[field]for t in rows],x)
    for side,sign in [('left',1.),('right',-1.)]:
        u,v=[ids[side+k]for k in ('arm','forearm')]
        base=norm(a.jp[v]-a.jp[u])
        out=norm(base-up*(up@base))
        fwd=np.cross(out,up)*sign
        d=norm(np.einsum('nij,nj->ni',T,world[:,v]-world[:,u]))
        el=np.degrees(np.arcsin(np.clip(d@up,-1.,1.)))
        keys(a.arm[side],el-np.degrees(np.arcsin(base@up)),'elevation')
        reach=a.reach[side]
        if len(reach):
            az=np.degrees(np.arctan2(d@fwd,d@out))
            A,ai=np.unique([t['azimuth']for t in reach],return_inverse=True)
            E,ei=np.unique([t['elevation']for t in reach],return_inverse=True)
            wa=linear(A,az)
            we=linear(E,el,False)
            decay=np.cos(np.radians(el))**2/np.maximum(np.cos(np.radians(el.clip(E.min(),E.max())))**2,.000001)
            result[:,[numeric[t['shape']]for t in reach]]=wa[:,ai]*we[:,ei]*np.minimum(decay,1.)[:,None]
    for b in a.bend:
        l,m,r=[world[:,ids[b[k]]] for k in ('from','joint','to')]
        def direction(v):return norm(np.einsum('nij,nj->ni',T,v))
        y=np.sum(direction(m-l)*direction(r-m),axis=1)
        keys(b['keys'],np.degrees(np.arccos(np.clip(y,-1.,1.))),'degrees')
    rotations={}
    def R(j):
        if j not in rotations:
            k=a.idx[j]
            rotations[j]=relative(x,k,a.parents[k])
        return rotations[j]
    for row in a.features:
        if row.get('mode') in ('kneePressure','kneeMedial','kneeLateral'):
            result[:,numeric[row['shape']]]=knee_pressure(a,x,row['joint'],row['mode'])
            continue
        if row.get('mode')=='hipAir':
            result[:,numeric[row['shape']]]=hip_air(a,x,row['joint'])
            continue
        j=row['joint'];i=row['axis'];k=row['to']
        y=R(j)[:,k,i]
        if i==k:y=.5*(1.-y)
        if 'gate' in row:
            c=row['along']
            y=y*(.5*(1.-R(row['gate'])[:,c,c]))**2
        result[:,numeric[row['shape']]]=y.clip(-1.,1.)
    if check:
        sel=np.unique(np.linspace(0,len(x)-1,check,dtype=int))
        difference=np.abs(result[sel]-np.stack([a.weights(q) for q in x[sel]]))
        ij=np.unravel_index(np.argmax(difference),difference.shape)
        assert difference.max()<.0000009,(difference.max(),a.names[ij[1]])
    return result
