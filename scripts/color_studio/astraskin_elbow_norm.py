"""Bound the actual posed-normal rotation in very compressed arm skin."""
from astraskin_elbow_finish import *

def limit(p,edit,deg=7.5):
    ids=edit.ids
    blk=Poses(p,ids)
    n=len(ids)
    active=np.ones(n)
    peak=np.zeros(n);row=np.zeros(n,int)
    tangent=np.tan(np.deg2rad(deg))
    for i in range(0,len(p.F),192):
        sl=slice(i,i+192)
        M=p.mat[sl]
        shape=(len(M),len(ids),3)
        U=M[:,:,:3,:].copy()
        U[...,3]=0.
        Q=np.zeros(U.shape[:2]+(8,),np.float32)
        Q[:,:,:4]=quat(U[:,:,:,:3])
        u=np.empty(shape,'f')
        v=np.empty(shape,'f')
        a=blk.n+(p.weights[sl]@blk.shade).reshape(shape)
        b=(p.weights[sl][:,p.cols]@edit.dn.astype('f').reshape(len(p.names),-1)).reshape(shape)
        skin_fast(blk.j,blk.w,blk.d,U,Q,a,u)
        skin_fast(blk.j,blk.w,blk.d,U,Q,b,v)
        un=norm(u)
        mag=length(u)
        parallel=dot(v,un)
        orth=np.sqrt(np.maximum(0.,dot(v,v)-parallel**2))
        bounded=tangent*mag/np.maximum(1.e-9,orth-tangent*parallel)
        active=np.minimum(active,bounded.min(0))
        chord=length(norm(u+v)-un)
        update=chord.max(0)>peak
        row[update]=i+chord.argmax(0)[update]
        peak=np.maximum(peak,chord.max(0))
    # Smooth the attenuation over two adjacent rings without violating it.
    atten=active.copy()
    indices=np.full(p.n,-1,int);indices[ids]=np.arange(n)
    E=indices[edges(p.f)]
    a,b=E[(E>=0).all(1)].T
    for j in range(3):
        low=atten.copy()
        np.minimum.at(low,a,atten[b])
        np.minimum.at(low,b,atten[a])
        atten=.46*atten+.54*low
    k=peak.argmax()
    print('guard',p.name,'largest chord',round(float(peak[k]),5),'row',int(row[k]),'xyz',p.offset[ids[k]].round(1),
          'over limit',int((active<1.).sum()),'support',int((atten<1.).sum()),'floor',round(float(active.min()),3),flush=True)
    np.savez(OUT/f'{p.name}-normalguard.npz',ids=ids,peak=peak,rows=row,scale=atten,raw=active)
    return SimpleNamespace(ids=edit.ids,d=edit.d,dn=edit.dn*atten[None,:,None])

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('source');parser.add_argument('dest')
    parser.add_argument('--degrees',type=float,default=7.5)
    args=parser.parse_args()
    assert args.dest.startswith('skinAstraElbow')
    for side in args.sides:
        p=locations(read(PAIR[0],side))
        e=from_patch(p,args.source)
        candidate=limit(p,e,args.degrees)
        final=output(p,candidate,args.dest)
        check_motion(p,final,args.dest)
        detail(p,final,args.dest)
        del p
        gc.collect()
