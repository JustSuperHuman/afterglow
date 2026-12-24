"""Re-linearize actual skinned contacts after moving each arm around a solid volume.
Store a per-sample guide only for the offline fit and compare exact surfaces.
"""
from arm_costs import *
from arm_assess import restore
from press_dataset import Samples,batches,to_np,torch
from batched_response import coefficients
from body_check import classify,Surface,record,set_num_threads
import shutil

def action(a,r,o):
    z=np.zeros((len(r.store),2,4))
    if o.field:
        net=read(a,o.field)
        for i in range(0,len(z),1200):
            s=slice(i,i+1200);m=r.matrices(s)
            z[s]=response(*controls(a,m)[:2],net)
    else:
        d=np.load(W/'work'/o.course/(a.who+'-course.npz'))
        z[d['rows']]=d['y']
    return z
def adjust(a,m,y,o):
    dst=place(a,m,y,controls(a,m))
    dst=restore(a,m,dst,o.resettle)
    return dst,coefficients(a,dst,0)
def check(a,r,o):
    z=action(a,r,o)
    idx=np.flatnonzero(((a.first>=a.offsets[1])&(a.first<a.offsets[4]))|(a.first<a.offsets[1]))
    lut=np.full(len(a.p),-1);lut[idx]=np.arange(len(idx))
    f=lut[a.f];f=f[(f>=0).all(1)]
    from collections import Counter
    s=Surface(a.p[idx],f)
    regions,fields=classify(a,idx)
    fields[a.first[idx]<a.offsets[1]]=len(regions)
    labels=np.append(regions,'head')
    skin=Skin(a,idx,normals=False)
    rows=np.concatenate([np.arange(r.steps[i]+j,r.steps[i]+k+1,o.stride)for i,j,k in np.asarray(o.watch).reshape(-1,3)])
    for q in o.check:
        total=[];which=[];counts=Counter();allpairs=[]
        Y=z
        if q!='ref' and q!='input':
            m=r.matrices(rows);Y=z.copy()
            Y[rows]=response(*controls(a,m)[:2],read(a,q))
        for j in range(0,len(rows),10):
            b=rows[j:j+10];m=r.matrices(b)
            if q=='input':T=m;w=r.coefs(b)
            else:T,w=adjust(a,m,Y[b],o)
            xyz=to_np(skin.evaluate(T,w,False)[0])
            hits,iv=record(xyz,s.edges,s.f,s.nodes,24000)
            for u,h in enumerate(hits):
                if not h:continue
                if h<=24000:
                    e=s.edges[iv[u,:h,0]];tri=s.f[iv[u,:h,1]]
                else:e,tri=s.pairs(xyz[u])
                p=np.sort(np.c_[fields[e[:,0]],fields[tri[:,0]]],axis=1)
                p=p[p[:,0]<len(regions)]
                if not len(p):continue
                names=[labels[l]+'-'+labels[h] for l,h in np.unique(p,axis=0)]
                rel=[k for k in names if any(w in k for w in ('hand','elbow','forearm','wrist','shoulder'))]
                total.append([int(b[u]),int(len(p)),r.name(b[u]),names]);allpairs.extend(rel)
                if rel:which.append(int(b[u]))
                counts.update(names)
        print(a.who,q,'any',len(total),'arms',len(which),'of',len(rows),Counter(allpairs).most_common(12),'top',sorted(total,key=lambda q:-q[1])[:2],flush=True)
        (W/'metrics'/(a.who+'-'+o.dest+'-'+q+'-ribbon.json')).write_text(json.dumps(total))

def planes(a,r,o):
    z=action(a,r,o)
    folder=W/'work'/o.dest;folder.mkdir(exist_ok=True,parents=True)
    old=W/'work'/o.old
    # Remote frames keep the original local linearization. Include changed
    # frames in the lower-body pass, even where both hands were already clear.
    oldsrc=Reader(a,'motion59')
    relevant=np.max(abs(z),axis=(1,2))>1.e-6
    for j in range(0,len(z),1703):
        s=slice(j,j+1703)
        relevant[s]|=np.max(abs(oldsrc.matrices(s)-r.matrices(s)),axis=(1,2,3))>.00015
    focus=np.flatnonzero(relevant)
    print(a.who,len(focus),'updated out of',len(z),flush=True)
    if o.dense or o.distal:focus=np.arange(len(z))
    key=a.who+'-'
    dst=folder/(key+'reference.npy')
    np.save(dst,z.astype('f'))
    arrays={}
    for k in ['x','g','gap','J','K','L','near','cat','static','H','T']:
        f=folder/(key+k+'.npy')
        if o.distal:continue
        shutil.copyfile(old/f.name,f)
        arrays[k]=np.load(f,mmap_mode='r+')
    src=np.load(old/(key+'gap.npy'),mmap_mode='r')
    base=src.min(-1)
    after=base.copy()
    start=time.monotonic()
    g=Samples(a,o.density)
    make=batches(a,g,o)
    for k in range(0,len(focus),o.group):
        use=focus[k:k+o.group]
        m=r.matrices(use);y=z[use]
        T,c=adjust(a,m,y,o)
        points=[]
        for j in range(0,len(use),o.size):
            sl=slice(j,j+o.size)
            points.append(to_np(make(*g.xyz(T[sl],c[sl],raw=True))))
        data=np.concatenate(points,0).astype(float)
        after[use]=data[...,13].min(-1)
        out=clamp_plane(a,m,data,o,y)
        for name,v in out.items():
            if name not in arrays:
                path=folder/(key+name+'.npy')
                arrays[name]=np.lib.format.open_memmap(path,dtype='f',mode='w+',shape=(len(z),*v.shape[1:]))
            arrays[name][use]=v
        if k%(o.group*8)==0:print(k,'of',len(focus),round(time.monotonic()-start,1),flush=True)
    for v in arrays.values():v.flush()
    for tag,field in [('original',base),('guide',after)]:
        g=field.min(1)
        print(a.who,tag,[(h,int((g<h).sum()))for h in (-25,-10,-3,0,3)],'worst',[(r.name(i),int(g[i]))for i in np.argsort(g)[:6]],flush=True)
    np.save(folder/(key+'after.npy'),after)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('dest')
    p.add_argument('--who',choices=PAIR,nargs='+',default=PAIR);p.add_argument('--tag',default='trial52')
    p.add_argument('--source',default='march66');p.add_argument('--old',default='planes60')
    p.add_argument('--course',default='route70');p.add_argument('--field')
    p.add_argument('--group',type=int,default=320);p.add_argument('--size',type=int,default=20)
    p.add_argument('--stride',type=int,default=1)
    p.add_argument('--watch',type=int,nargs='+',default=[10,378,407])
    p.add_argument('--check',nargs='*',default=None)
    p.add_argument('--resettle',action='store_true');p.add_argument('--dense',action='store_true')
    p.add_argument('--density',type=float,default=1.28)
    p.add_argument('--mutual',type=float,default=0.);p.add_argument('--distal',action='store_true')
    p.add_argument('--inward',type=float,default=.83);p.add_argument('--inside',type=float,default=.75)
    o=p.parse_args()
    torch.set_num_threads(3);set_num_threads(4)
    for who in o.who:
        a=Model(who,o.tag)
        r=Reader(a,o.source)
        if o.check is not None:check(a,r,o)
        else:planes(a,r,o)
        del a,r
