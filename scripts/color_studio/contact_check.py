"""Measure equipment clearance with the actual DQS mesh, neutral head geometry and kit."""
from performance import *
from color_glb import Glb

def tube(r,h,radius,half):
    a=r-radius;b=abs(h)-half
    return np.minimum(np.maximum(a,b),0)+np.hypot(a.clip(min=0),b.clip(min=0))

def body(a,space=2,device='cpu'):
    v=np.arange(0,len(a.p),space)
    core=Skin(a,v,normals=False,device=device)
    part=np.searchsorted(a.offsets[1:],a.first[v])
    hand=(abs(a.p[v,0])>a.hand-.015)&(a.p[v,1]>a.hh-.166)
    part[hand]=6
    x=[];idx=[];wt=[]
    add=[6,13,14] if a.who=='mr-color' else [7]
    for mesh in a.g.gltf['meshes']:
        for pr in mesh['primitives']:
            if pr['material'] not in add:continue
            attrs=pr['attributes']
            for k,arr in zip(['POSITION','JOINTS_0','WEIGHTS_0'],[x,idx,wt]):arr.append(a.g.accessor(attrs[k])[::space])
    px=tensor(np.vstack(x),device)
    ids=torch.tensor(np.vstack(idx).astype('int64'),device=device)
    weights=tensor(np.vstack(wt),device)
    weights/=weights.sum(1,keepdims=True).clamp_min(1.e-6)
    part=np.r_[part,np.full(len(px),7)]
    def read(m,w):
        from studio import dual_skin
        q=core.evaluate(m,w,False)[0]
        v=tensor(m[:,:,:3,:],device)
        a=dual_skin(v,None,ids,weights,None)
        return to_np(torch.cat((q,mul3(a[...,:3],px)+a[...,3]),1))
    return read,part

def run(a,label,stride=3,step=4,device='cpu',only=()):
    read,part=body(a,stride,device)
    folder=W/'perform'/label/a.who
    grip=path(a)
    if not grip.is_file():grip=W/'work'/'grasp1'/a.who/'grips.npz'
    config=np.load(grip)
    for file in sorted(folder.glob('*.npz')):
        slug=file.stem
        if only and slug not in only:continue
        clip=dict(np.load(file))
        m=clip['mat'][::step];w=clip['w'][::step];p=clip['gear'][::step]
        kit=clip['kit'].tolist()
        if not kit:continue
        bar=len(kit)==1
        data=json.loads((W/'sources'/a.who/(slug+'.json')).read_text())['hardware']
        worst={}
        for t in range(0,len(m),8):
            sl=slice(t,t+8)
            q=read(m[sl],w[sl])
            for j,key in enumerate(kit):
                obj=p[sl,j]
                center=obj[:,:3,3]
                axis=obj[:,:3,1]
                r,h=distance(a,q,center,axis)
                width=abs(h)
                R=config['radius'][(2 if bar else 0)+j]
                if bar:
                    rad=data[0][1][0]
                    plates=tube(r,width-.600,rad,.025)
                    shaft=tube(r,h,R,.572)
                    below=center[:,1]-abs(axis[:,1])*.625-np.sqrt(1.-axis[:,1]**2)*rad
                    worst['floor']=min(worst.get('floor',1),below.min())
                else:
                    from load_path import width as half_span
                    f=half_span(a,data[j][2][2])
                    # Account for the rounded edge on both rims of the dumbbell.
                    plates=tube(r,width-f,.066,.0215)-.006
                    shaft=tube(r,h,R,f-.0275)
                for desc,z in [('weight',plates),('shaft',shaft)]:
                    if j==0:label='L' if not bar else 'bar'
                    else:label='R'
                    for k in range(8):
                        if k==6 and desc=='shaft':continue
                        rows=part==k
                        if rows.any():
                            dist=z[:,rows]
                            i,v=np.unravel_index(np.argmin(dist),dist.shape)
                            value=dist[i,v]
                            if value<.009 and (label+desc+str(k) not in worst or value<worst[label+desc+str(k)][0]):
                                worst[label+desc+str(k)]=[value,(t+i)*step]
        print(a.who,slug,{k:round(float(v)*1000,2)if k=='floor' else (round(float(v[0])*1e3,1),int(v[1])) for k,v in worst.items()},flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('label')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--stride',type=int,default=3)
    p.add_argument('--step',type=int,default=4)
    p.add_argument('--device',default='cpu')
    p.add_argument('--only',nargs='+',default=[])
    args=p.parse_args()
    torch.set_num_threads(7)
    for who in ([args.who] if args.who else PAIR):
        from bend_view import ready
        run(ready(who,args.tag),args.label,args.stride,args.step,args.device,args.only)
