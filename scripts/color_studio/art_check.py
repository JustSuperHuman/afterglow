"""Local mesh, lighting and contact checks over complete filmed takes."""
from critical import *
from light_direction import take_data
from stance import live
from barrier import record
from quality import classify
import argparse,torch,time

def check(a,o,k,side):
    p=Patch(a,k,side)
    if k=='Elbow':
        x=abs(p.p[:,0])-a.elbow*1000.
        reduce_patch(p,(x>-199)&(x<196))
    S=region_values(p)
    good=(S[5]>=1.5)&(S[7]>.01);use=(S[6]>2.5)&(S[8]>.01)
    m,w,l=take_data(a,o.slate)
    cut=len(m)
    if o.live:
        Y,Z,keys=live(o.live,a.who)
        m=np.concatenate([m,Y]);w=np.concatenate([w,complete_weights(a,Y,Z)])
        l=np.r_[l,keys.astype('U')]
    selected=np.arange(len(m))[::o.skip]
    useSkin=Skin(a,p.ix)
    mesh=Surface(p.p,p.faces)
    if o.fast:
        from gpu_crossings import FastSurface
        audit=FastSurface(mesh)
    hits=[]
    tick=time.monotonic()
    for j in range(0,len(selected),28):
        r=selected[j:j+28]
        q,N=useSkin.evaluate(m[r],w[r])
        e,b,c,v=measure(q*1.e3,N,S)
        quality=torch.stack([((e>2)&good).sum(1),((e<.35)&good).sum(1),((c<0)&use).sum(1),
            ((c<.7071)&use).sum(1),((b<.1)&use).sum(1),((v<.1)&use).sum(1),
            e[:,good].amax(1),e[:,good].amin(1),c[:,use].amin(1)],1)
        if o.fast:h=audit.count(q)
        else:h,_=record(to_np(q),mesh.edges,mesh.f,mesh.nodes,8192)
        hits.append(np.c_[h,to_np(quality)])
    z=np.concatenate(hits,0)
    print(o.who,a.tag,p.id,len(z),'in',round(time.monotonic()-tick,2),'sec',flush=True)
    for field,mask in [('shot',selected<cut),('extra',selected>=cut)]:
        s=z[mask]
        if not len(s):continue
        n=l[selected[mask]]
        totals=s[:,:7].sum(0)
        print(a.tag,p.id,field,'hits long short reversed shading project collapsed',totals.astype(int).tolist(),
            'poses',(s[:,:7]>0.).sum(0).tolist(),'extreme',np.round([s[:,7].max(),s[:,8].min(),s[:,9].min()],3),
            'contact(s)',n[s[:,0]>0][:8].tolist(),flush=True)
    np.savez(W/'metrics'/f'{a.who}-{a.tag}-{p.id}-{o.slate}-art.npz',hits=z,labels=l[selected],rows=selected,cut=cut)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+')
    p.add_argument('--who',choices=PAIR,default='mr-color');p.add_argument('--slate',default='staged34')
    p.add_argument('--live');p.add_argument('--skip',type=int,default=1)
    p.add_argument('--sides',nargs='+',default=SIDES);p.add_argument('--groups',nargs='+',default=['Elbow'])
    p.add_argument('--fast',action='store_true')
    o=p.parse_args()
    torch.set_num_threads(3);set_num_threads(4)
    for tag in o.tags:
        a=ready(o.who,tag);a.tag=tag
        for group in o.groups:
            for side in (['']if group in ('Pelvis','Waist')else o.sides):check(a,o,group,side)
        del a
