"""Measure the moving contour, edge stretch and normal quality of each leg."""
from astraleg_audit import *
from astraleg_sculpt import Leg,mapping
from studio import position,norm,unit
from scipy.ndimage import gaussian_filter1d


def outline(a,side,vertices,edges,m):
    # Project a side contour through the production close-up of the deep squat.
    s=1 if side=='Left' else -1
    mid=position(m,a.jp)[a.idx[side+'Leg']]*1.e3+np.array([0.,31.,0.])
    az,el=np.deg2rad([56.*s,14.])
    view=np.array([np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)])
    right=norm(np.cross([0.,1.,0.],view))
    top=norm(np.cross(view,right))
    q=(vertices-mid)@np.stack([s*right,top,view],axis=1)
    q[:,:2]/=1.-q[:,2:]/(429.*101/36.)
    heights=np.arange(-80.,36.)
    a0,c0=q[edges[:,0],:2],q[edges[:,1],:2]
    xy=[]
    for y in heights:
        cross=(a0[:,1]>=y)!=(c0[:,1]>=y)
        u,v=a0[cross],c0[cross]
        x=u[:,0]+(y-u[:,1])*(v[:,0]-u[:,0])/(v[:,1]-u[:,1])
        xy.append(np.min(x))
    xy=np.array(xy)
    smooth=gaussian_filter1d(xy,9.)
    bump=np.max((smooth-xy)[25:74])
    return dict(heights=heights[::5].tolist(),profile=xy[::5].round(3).tolist(),
                residual=float(bump),peak=float(-xy[25:74].min()))


def geometry(b,before,after):
    edges=np.unique(np.sort(np.vstack([b.f[:,[0,1]],b.f[:,[0,2]],b.f[:,[1,2]]]),axis=1),axis=0)
    l,r=edges.T
    dist=(before.p[l]-before.p[r]).norm(dim=-1)
    e=(dist>.0015)&(dist<.04)
    i,j,k=b.f.T
    area=torch.linalg.cross(before.p[j]-before.p[i],before.p[k]-before.p[i]).norm(dim=-1)
    nz=area>2.5e-6
    e=edges[to_np(e)]
    f=b.f[to_np(nz)]
    old=b.p
    y=old[:,1]
    masks={'foot':y<177.,'shaft':(y>=177.)&(y<b.knee[1]-131.),
           'knee':(y>=b.knee[1]-131.)&(y<b.knee[1]+116.)}
    return edges,{name:(e[use[e].all(1)],f[use[f].all(1)],use)for name,use in masks.items()}


def quality(p,q,n,e,f):
    i,j,k=torch.as_tensor(f,dtype=torch.int64).T
    l,r=torch.as_tensor(e,dtype=torch.int64).T
    ratio=(q[:,l]-q[:,r]).norm(dim=-1)/(p[l]-p[r]).norm(dim=-1)
    cross=torch.linalg.cross(q[:,j]-q[:,i],q[:,k]-q[:,i])
    ref=torch.linalg.cross(p[j]-p[i],p[k]-p[i])
    area=cross.norm(dim=-1)/ref.norm(dim=-1)
    facing=(unit(cross)*unit(n[:,i]+n[:,j]+n[:,k])).sum(-1)
    strain=(ratio-1.3).relu().square()+(.69-ratio).relu().square()
    return dict(over2=int((ratio>2.).sum()),under035=int((ratio<.35).sum()),
        reversed=int((facing<0.).sum()),badNormals=int((facing<.7071).sum()),
        collapsed=int((area<.1).sum()),strain=float(strain.sum()),worst=float(ratio.max()),
        mismatch=float((1.-facing).clamp_min(0.).sum()))


def run_side(a,side,opt):
    b=Leg(a,side)
    before=Skin(a,b.ids)
    load(a,opt.tag,side)
    after=Skin(a,b.ids)
    m,w,labels=captures(a,opt.take)
    idx=np.arange(0,len(m),opt.step)
    close=f'{opt.take}/squat/55'
    if close in labels:idx=np.unique(np.r_[idx,labels.index(close)])
    if opt.toes:
        from astraleg_toes import toe_cases
        idx,_=toe_cases(a,side,w)
        idx=idx[::opt.step]
        stress=[i for i,key in enumerate(labels)if key in {
            'test/holdout/'+str(n)for n in [624,626,633,636]}]
        idx=np.unique(np.r_[idx,np.asarray(stress,dtype=int)])
        if opt.stress:idx=np.asarray(stress,dtype=int)
    if opt.plantar:
        idx=np.asarray([labels.index(k)for k in ('test/holdout/849','secondary/capture/460')])
    ed,areas=geometry(b,before,after)
    counts={k:{n:Counter()for n in ('before','after')}for k in areas}
    peaks={k:0. for k in areas}
    camera={}
    for j in range(0,len(idx),12):
        rows=idx[j:j+12]
        q0,n0=before.evaluate(m[rows],w[rows])
        q1,n1=after.evaluate(m[rows],w[rows])
        delta=(q1-q0).norm(dim=-1)*1000.
        if close in labels and labels.index(close) in rows:
            i=np.where(rows==labels.index(close))[0][0]
            camera={key:outline(a,side,to_np(q[i])*1.e3,ed,m[rows[i]])
                    for key,q in [('before',q0),('after',q1)]}
        for name,(e,f,use) in areas.items():
            peaks[name]=max(peaks[name],float(delta[:,use].max()))
            for state,skin,q,n in [('before',before,q0,n0),('after',after,q1,n1)]:
                vals=quality(skin.p,q,n,e,f)
                counter=counts[name][state]
                counter['worst']=max(counter['worst'],vals.pop('worst'))
                counter.update(vals)
    for key,d in counts.items():
        print(a.who,side,key,'mm',round(peaks[key],3),
              {k:[round(d[n][k],3)for n in d]for k in d['before']},flush=True)
    if camera:print(a.who,side,'corner residual mm',[round(c['residual'],3)for c in camera.values()],flush=True)
    result=dict(sampleCount=len(idx),stride=opt.step,peakShift=peaks,areas=counts,corner=camera)
    suffix='-heel' if opt.plantar else '-stress' if opt.stress else '-oblique' if opt.toes else ''
    out=BASE/opt.tag/f'{a.who}-{side}-{opt.take}-quality{suffix}.json'
    out.write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--sides',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--step',type=int,default=6)
    p.add_argument('--take',default='active')
    p.add_argument('--toes',action='store_true')
    p.add_argument('--stress',action='store_true')
    p.add_argument('--plantar',action='store_true')
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    p.add_argument('--proportion',action='store_true')
    opt=p.parse_args()
    torch.set_num_threads(opt.threads)
    if opt.proportion:
        from astraleg_compare import TARGET as sources
    else:sources=SOURCES
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,sources[who])
        for side in opt.sides:run_side(a,side,opt)
        del a
        gc.collect()
