"""Exact response audit, with every moved edge and every moved face tested."""
from astraskin_elbow_fit import *
from astraskin_digit_mirror import Reverse

def load_edit(p,label):
    candidate=OUT/f'{p.name}-{label}.npz'
    if candidate.exists():return prior_data(p,label)
    if label=='base':return None
    return from_patch(p,label)

def scope(p,edit,mode):
    changed=np.zeros(p.n,bool)
    if edit is not None:
        changed[edit.ids]=np.max(np.abs(edit.d),axis=(0,2))>0.
    else:changed[:]=True
    if mode in ('contacts','material'):
        touched=p.f[changed[p.f].any(1)]
        ids=np.unique(touched)
    else:
        ids=np.flatnonzero(abs(p.offset[:,0])<135.)if mode=='limb'else np.arange(p.n)
    if edit is not None:ids=np.union1d(ids,edit.ids)
    ix=np.full(p.n,-1,np.int32);ix[ids]=np.arange(len(ids))
    el=(ix[p.f]>=0).all(1)
    faces=p.f[el]
    if mode=='full':
        local=faces[(abs(p.offset[faces,0])<135.).all(1)]
    else:local=faces
    e,r,f,a=tables(p,local)
    extended=edges(faces)
    moveE=changed[extended].any(1);moveF=changed[faces].any(1)
    tris=[]
    if mode not in ('material','limb'):
        tris=[Surface(p.b[ids],ix[faces],ix[extended[moveE]])]
        if np.any(~moveE)and np.any(moveF):
            tris.append(Reverse(p.b[ids],ix[faces[moveF]],ix[extended[~moveE]]))
    return SimpleNamespace(ids=ids,index=ix,surfaces=tris,part=(ix[e],r,ix[f],a),faces=f)

def health(p,label,edit,mode='material',rows=None):
    t=scope(p,edit,mode)
    blk=posed_block(p,t,edit)
    if rows is None:rows=np.arange(len(p.F))
    print(p.name,mode,label,len(t.ids),len(t.faces),'poses',len(rows),flush=True)
    start=time.monotonic();last=start
    vals=[];out=[]
    for j in range(0,len(rows),175):
        sel=rows[j:j+175]
        q,N,_=blk.transform(sel,fast=True)
        vals.append(metrics(q,N,*t.part))
        if t.surfaces:collect(t,out,sel,q)
        if time.monotonic()-last>40.:
            print('scan',p.name,sel[-1],'hits',sum(len(data)for data in out),'seconds',round(time.monotonic()-start,1),flush=True)
            last=time.monotonic()
    z=np.concatenate(vals)
    rec=np.vstack(out)if out else np.empty((0,6),int)
    r,iv=rec[:,0],rec[:,1:]
    span=length(p.b[iv[:,:2]].mean(1)-p.b[iv[:,2:]].mean(1))
    movement=travel(p,edit.d)if edit is not None else np.zeros(len(p.F))
    for key,valid in [('dense',(rows<p.dense)&~handoff(p,rows)),('owner',handoff(p,rows)),
                      ('staged',(rows>=p.dense)&(rows<p.dense+p.staged)),
                      ('extra',(rows>=p.dense+p.staged)&(rows<p.hinge)),('hinge',rows>=p.hinge)]:
        if not valid.any():continue
        ix=np.flatnonzero(valid)
        val=z[valid]
        k=ix[val[:,0].argmin()]
        h=r[np.isin(r,rows[valid])]
        print(key,'cuts',len(h),len(np.unique(h)),'inv',int(val[:,1].sum()),'min',round(float(val[:,0].min()),4),
              'dot',round(float(val[:,3].min()),3),'weakest',rows[k],p.offset[t.faces[int(z[k,12])]].mean(0).round(1),
              'max',round(float(movement[rows[valid]].max()),4),flush=True)
    print('time',round(time.monotonic()-start,1),flush=True)
    np.savez(OUT/f'{p.name}-{label}-health.npz',stats=z,drift=movement,rows=r,iv=iv,span=span,samples=rows,
             face=t.faces[z[:,12].astype(int)],mode=mode)
    return z,r,iv
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--mode',choices=['material','contacts','full','limb'],default='material')
    parser.add_argument('--keys',default='pure')
    parser.add_argument('--bank',default='set163')
    parser.add_argument('--samples',action='store_true')
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side,args.bank,keys=args.keys)
            edit=load_edit(p,args.label)
            if args.bank!='set163':p.name+='-'+args.bank
            sel=operating(p) if args.samples else None
            health(p,args.label,edit,args.mode,sel)
            del p
            gc.collect()
