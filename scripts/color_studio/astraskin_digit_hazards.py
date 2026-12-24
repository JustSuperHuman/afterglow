"""Sweep all recordings and exercise frames through the precise high152 skin inputs."""
from astraskin_digit_diagnose import *

@njit(parallel=True,cache=True)
def metrics(q,n,edges,edge_rest,faces,face_rest):
    out=np.zeros((len(q),16),np.float32)
    for t in prange(len(q)):
        f=out[t]
        f[0]=f[3]=f[4]=f[6]=1.e6
        x=q[t];y=n[t]
        for r in range(len(faces)):
            i,j,k=faces[r,0],faces[r,1],faces[r,2]
            a=x[j,0]-x[i,0];b=x[j,1]-x[i,1];c=x[j,2]-x[i,2]
            d=x[k,0]-x[i,0];e=x[k,1]-x[i,1];g=x[k,2]-x[i,2]
            u=b*g-c*e;v=c*d-a*g;w=a*e-b*d
            na=y[i,0]+y[j,0]+y[k,0];nb=y[i,1]+y[j,1]+y[k,1];nc=y[i,2]+y[j,2]+y[k,2]
            area=np.sqrt(max(u*u+v*v+w*w,1.e-12))
            proj=(na*u+nb*v+nc*w)/np.sqrt(max(na*na+nb*nb+nc*nc,1.e-12))
            B=proj/face_rest[r]
            A=area/face_rest[r]
            C=proj/area
            if B<f[0]:f[0]=B;f[12]=r
            if B<0.:f[1]+=1.
            if A<.1:f[2]+=1.
            if C<f[3]:f[3]=C
            if A<f[4]:f[4]=A
            if B<.12:f[5]+=1.
            if B<.17:f[10]+=(.17-B)**2
            if C<.25:f[13]+=1.
            if C<.6:f[14]+=1.
            if B<0. and face_rest[r]>=.056:f[15]+=1.
        for r in range(len(edges)):
            i,j=edges[r,0],edges[r,1]
            dx=x[i,0]-x[j,0];dy=x[i,1]-x[j,1];dz=x[i,2]-x[j,2]
            D=np.sqrt(dx*dx+dy*dy+dz*dz)/edge_rest[r]
            if D<f[6]:f[6]=D
            if D>f[7]:f[7]=D
            if D<.35:f[8]+=1.
            if D>2.:f[9]+=1.
            if D<.37:f[11]+=(.37-D)**2
            if D>1.93:f[11]+=(D-1.93)**2
    return out
def topology(p,rings=3):
    groups=clusters(p)
    selected=np.zeros(p.n,bool)
    tables=[]
    for h in groups:
        focus=np.unique(p.iv[h])
        dist=neighbors(p.n,p.f,focus,rings)
        active=dist<=rings
        faces=p.f[active[p.f].any(1)]
        selected[np.unique(faces)]=True
        tables.append((focus,faces))
    ids=np.flatnonzero(selected)
    lut=np.full(p.n,-1,np.int32);lut[ids]=np.arange(len(ids))
    parts=[]
    for focus,faces in tables:
        f=lut[faces]
        edge=edges(f)
        b=p.b[ids]
        l=length(b[edge[:,1]]-b[edge[:,0]]).astype('f')
        v=length(np.cross(b[f[:,1]]-b[f[:,0]],b[f[:,2]]-b[f[:,0]])).astype('f')
        assert min(l.min(),v.min())>1.e-7
        parts.append((edge,l,f,v))
    return SimpleNamespace(ids=ids,index=lut,parts=parts,groups=groups)
def posed_block(p,t,edit=None):
    blk=Poses(p,t.ids)
    if edit is not None:
        ix=t.index[edit.ids]
        assert ix.min()>=0
        for field,change,c in [(blk.field,edit.d,.001),(blk.shade,edit.dn,1.)]:
            arr=field.reshape(len(p.field),len(t.ids),3)
            arr[np.ix_(p.cols,ix)]+=change*c
    return blk
def sweep(p,label='base',edit=None,batch=240):
    start=time.monotonic()
    t=topology(p)
    blk=posed_block(p,t,edit)
    n=len(p.mat)
    print('sweep',p.name,label,len(t.ids),'vertices',len(t.groups),'regions',n,'poses',flush=True)
    all_stats=[]
    for j in range(0,n,batch):
        rows=slice(j,j+batch)
        q,N,_=blk.transform(rows,fast=True)
        if j==0:
            Q,normals,_=blk.transform(slice(0,3))
            assert length(Q-q[:3]).max()<.0015 and length(normals-N[:3]).max()<1.e-4
        all_stats.append(np.stack([metrics(q,N,*s)for s in t.parts],1))
    out=np.vstack(all_stats)
    np.savez(OUT/f'{p.name}-{label}-raw.npz',stats=out)
    for i,group in enumerate(t.groups):
        basic=out[:p.dense,i]
        film=out[p.dense:,i]
        print(i,'min',round(float(basic[:,0].min()),3),'inv total',int(basic[:,1].sum()),'outside',
              int(np.delete(basic[:,1],np.unique(p.rows[group])).sum()),'film',round(float(film[:,0].min()),3),
              int(film[:,1].sum()),'near',int(basic[:,5].sum()),'edge',
              round(float(basic[:,6].min()),3),round(float(basic[:,7].max()),3),flush=True)
    print('time',round(time.monotonic()-start,2),flush=True)
    return out
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('--label',default='base')
    opt=parser.parse_args()
    for actor in opt.who:
        for side in opt.sides:
            p=read(actor,side)
            edit=None if opt.label=='base' else trial(p) if opt.label=='trial' else patch(p,W/opt.label/p.actor/(opt.label+'-'+p.side+'Digits.npz'))
            sweep(p,opt.label,edit)
            del p
            gc.collect()
