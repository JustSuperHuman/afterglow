"""Screen all arm and leg triangles vs the face, hair and headband.
Keep the meshes separate for the two directions of the segment-triangle check.
"""
from attachments import head
from body_check import *
from stance import live
from collision import batched

def component(a,ids):
    ind=np.flatnonzero(ids)
    rel=np.full(len(a.p),-1,int)
    rel[ind]=np.arange(len(ind))
    f=rel[a.f[ids[a.f].all(1)]]
    return ind,f

def report(a,info,o):
    ids,arms=component(a,(a.first<a.offsets[4])&(a.first>=a.offsets[1])&((abs(a.p[:,0])>.27)|(a.p[:,1]<a.hy+.02)))
    hi,hf=component(a,a.first<a.offsets[1])
    k=head(a)
    hf=np.vstack((hf,k.f+len(hi)))+len(ids)
    p=np.concatenate((a.p[ids],a.p[hi],k.p))
    v=Surface(p,arms);u=Surface(p,hf)
    body=Skin(a,np.r_[ids,hi],normals=False)
    groups=[]
    names,kind=classify(a,ids)
    for j in range(len(names)):
        g=np.flatnonzero(kind==j)
        if len(g):groups.append(g)
    print(a.who,'testing',len(ids),'limb against',len(p)-len(ids),'head vertices',flush=True)
    t0=time.monotonic()
    for key,rows,m,w in info:
        res=[];nnear=0
        for i in range(0,len(m),10):
            z=slice(i,i+10)
            q=to_np(body.evaluate(m[z],w[z],False)[0])
            loc=np.concatenate([q,k.evaluate(m[z])],axis=1).astype('f',copy=False)
            # A triangle may remain outside the other's AABB even for a
            # contact between long edges, so only reject entire limbs.
            sub=loc[:,len(ids):]
            lo=sub.min(1);hi=sub.max(1)
            near=np.zeros(len(loc),bool)
            for c in groups:
                pts=loc[:,c]
                near|=((pts.max(1)>=lo).all(1)&(pts.min(1)<=hi).all(1))
            for j in np.flatnonzero(near):
                frame=loc[j]
                # Only edges whose boxes overlap the head box can cross it.
                limit=(frame[:len(ids)]>=lo[j]-.045).all(1)&(frame[:len(ids)]<=hi[j]+.045).all(1)
                if not limit.any():continue
                nnear+=1
                raw,t=v.edges,u.edges
                from collision import crossings
                buf=np.zeros((0,2),np.int32)
                n=crossings(frame,raw[limit[raw].any(1)],u.f,u.nodes,buf)
                n+=crossings(frame,t,v.f,v.nodes,buf)
                if n:res.append((int(rows[i+j]),int(n)))
        print(a.who,key,len(m),'broad',nnear,'crossings',len(res),res[:35],'elapsed',round(time.monotonic()-t0,1),flush=True)
        name=W/'metrics'/f'{a.who}-{o.tag}-{key}-head.json'
        name.write_text(json.dumps(dict(count=len(m),hits=res)))
        
if __name__=='__main__':
    opt=argparse.ArgumentParser()
    opt.add_argument('tag');opt.add_argument('--who',choices=PAIR,nargs='+',default=PAIR)
    opt.add_argument('--film',default='staged34');opt.add_argument('--cap',default='guard52')
    o=opt.parse_args()
    torch.set_num_threads(5);set_num_threads(4)
    for who in o.who:
        a=ready(who,o.tag);info=[]
        if o.film!='off':
            for name in [t.slug for t in programs[who]]+['switch','release']:
                d=np.load(W/'perform'/o.film/who/(name+'.npz'))
                w=complete_weights(a,d['mat'],d['w'])
                info.append((o.film+'-'+name,np.arange(len(w)),d['mat'],w))
        if o.cap!='off':
            m,w,r=live(o.cap,who)
            info.append((o.cap,r,m,w))
        report(a,info,o)
        del a,info
