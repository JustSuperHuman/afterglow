"""Read-only study of opposing lower limbs in the set100 crossing steps.

The numerical offset trials translate a temporary copy of the two posed
surface clouds. No rig matrices, morph targets, takes or model files are
written. A clearance distance is a visual guide to the nearest exit,
not an inverse-kinematics correction.
"""
from astraleg_densepack import *
from body_check import classify
from clay import render
from studio import position
from collections import Counter
from scipy.spatial import cKDTree

WINDOWS=[(42307,42310),(42540,42545),(42582,42584),(50738,50739)]
UP=np.array([0.,1.,0.])


def pair_mesh(X,f,left):
    e=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[0,2]],f[:,[1,2]]]),axis=1),axis=0)
    return [Surface(X,f[(left[f]==s).all(1)],e[(left[e]!=s).all(1)])for s in (True,False)]


def crossings(q,surfs):
    return np.vstack([np.column_stack(z.pairs(q))for z in surfs])


def local_axes(a,m):
    def locate(name):
        return position(m[:,a.idx[name]],a.head(name))
    pts={s+b:locate(s+b)for s in SIDES for b in ('UpLeg','Leg','Foot','ToeBase')}
    root=(pts['LeftUpLeg']+pts['RightUpLeg'])*.5
    axis=pts['LeftUpLeg']-pts['RightUpLeg']
    axis[:,1]=0.
    lx=norm(axis)
    fw=norm(np.cross(lx,UP))
    return pts,root,np.stack([lx,np.broadcast_to(UP,lx.shape),fw],axis=1)


def detail(X,f,left,p,hit,axes,anchors,a):
    # Character-space signed left-foot motion relative to the right foot.
    # Keep enough neighboring surface to distinguish a shallow slide from a
    # translation through a toe, heel or calf.
    contact=p[np.unique(hit)]
    low=contact.min(0)-.148
    high=contact.max(0)+.148
    keep=np.all((p>low)&(p<high),axis=1)
    lut=np.full(len(p),-1,int)
    lut[keep]=np.arange(keep.sum())
    sub=lut[f[keep[f].all(1)]]
    side=left[keep]
    surfs=pair_mesh(X[keep],sub,side)
    base=p[keep]
    angles=np.arange(16)*np.pi/8
    dirs=np.vstack([np.c_[np.cos(angles),np.zeros(len(angles)),np.sin(angles)],
                    [0.,1.,0.],[0.,-1.,0.]])
    world=dirs@axes
    def count(vectors):
        result=[]
        for j in range(0,len(vectors),32):
            d=vectors[j:j+32]
            arr=np.repeat(base[None],len(d),axis=0)
            arr[:,side]+=d[:,None]*.001
            result.extend(surfs[0].count(arr)+surfs[1].count(arr))
        return np.asarray(result)
    lower=np.zeros(len(dirs))
    upper=np.full(len(dirs),np.inf)
    for distance in (3.,7.,12.,20.,32.,48.,72.,105.,138.):
        ids=np.flatnonzero(~np.isfinite(upper))
        if not len(ids):break
        n=count(world[ids]*distance)
        upper[ids[n==0]]=distance
        lower[ids[n>0]]=distance
    ids=np.flatnonzero(np.isfinite(upper))
    for _ in range(4):
        mid=(upper[ids]+lower[ids])*.5
        n=count(world[ids]*mid[:,None])
        upper[ids[n==0]]=mid[n==0]
        lower[ids[n>0]]=mid[n>0]
    best=int(np.argmin(upper[:16]))
    shift=upper[best]*dirs[best]if np.isfinite(upper[best])else np.full(3,np.nan)
    finite=lambda x:round(float(x),2)if np.isfinite(x)else None
    # Estimate heading and pole clearance by rotating the nearby posed skin
    # about fixed anatomical lines. The source skeleton remains immutable.
    # Report only coarse hints because this omits any subsequent re-skinning.
    height=X[keep,1]
    markers={}
    for limb,select in zip(SIDES,(side,~side)):
        h,k,foot=[anchors[limb+s]for s in ('UpLeg','Leg','Foot')]
        legaxis=norm(foot-h)
        key=limb+'Pole'
        markers[key+'RadiusMm']=round(float(np.linalg.norm(np.cross(legaxis,k-h))*1.e3),2)
        markers[limb+'ReachLeftMm']=round(float((np.linalg.norm(h-k)+np.linalg.norm(k-foot)-np.linalg.norm(h-foot))*1.e3),2)
        for kind,axis,axispt,weight in [
            ('Pole',legaxis,h,step((height-.067)/.062)*step((a.hy-.077-height)/.075)),
            ('Heading',UP,foot,step((.140-height)/.069))]:
            active=np.flatnonzero(select&(weight>0.))
            if not len(active):continue
            offset=base[active]-axispt
            u=np.cross(axis,offset)
            v=np.cross(axis,u)
            trial=np.asarray([1.,2.,4.,6.,9.,12.,16.,22.,30.])
            theta=np.repeat(trial,2)*np.tile([1.,-1.],len(trial))
            rad=np.deg2rad(theta[:,None,None]*weight[active][None,:,None])
            poses=np.repeat(base[None],len(theta),axis=0)
            poses[:,active]+=np.sin(rad)*u[None]+(1.-np.cos(rad))*v[None]
            n=surfs[0].count(poses)+surfs[1].count(poses)
            clean=theta[n==0]
            markers[limb+kind]=None if not len(clean)else float(clean[0])
            if kind=='Pole':
                delta=axes@np.cross(axis,k-h)*(1000.*np.pi/180.)
                markers[limb+'KneePerDeg']=np.round(delta,3).tolist()
    return dict(nearestXZmm=[finite(x)for x in shift[[0,2]]],
                byAxisMm={k:finite(upper[i])for i,k in zip([0,8,4,12,16,17],
                ['left','right','forward','back','up','down'])},
                polarMm=[finite(x)for x in upper[:16]],rotation=markers)


def chart(a,r,rows,X,f,L,world,N,links,root,axes,hits,out,opt):
    px=opt.px
    for title in ('Crossing','Profile'):
        strips=[]
        for lo,hi in WINDOWS:
            use=np.flatnonzero((rows>=lo)&(rows<=hi))
            peak=use[np.argmax([len(hits[i])for i in use])]
            times=[lo-3,lo,rows[peak],hi,hi+3]
            sel=np.searchsorted(rows,times)
            line=np.full((38,5*px,3),(31,25,20),'B')
            label=a.who+'    '+r.name(int(rows[peak]))+'    /    blue left    amber right'
            cv2.putText(line,label,(12,25),cv2.FONT_HERSHEY_DUPLEX,.55,(227,223,213),1,cv2.LINE_AA)
            strips.append(line)
            images=[]
            for j,k in enumerate(sel):
                left,up,fw=axes[k]
                color=np.where(L[f[:,0]],-.59,.6)
                if len(hits[k]):
                    hot=np.unique(hits[k])
                    color[np.isin(f,hot).any(1)]=1.
                v=world[k]
                feet=(links['LeftFoot'][k]+links['RightFoot'][k])*.5
                mid=feet*.68+root[k]*.32
                if title=='Crossing':
                    direction=norm(fw+.19*up)
                    width=1.01
                else:
                    direction=norm(.88*left+.39*fw+.54*up)
                    width=.72
                    mid=feet*.89+root[k]*.11
                z=render(v,N[k],f,color,mid,direction,up,width,px,aa=opt.aa)
                cv2.putText(z,str(rows[k])+'    '+str(len(hits[k]))+' hits',(9,px-12),
                    cv2.FONT_HERSHEY_DUPLEX,.44,(243,228,196),1,cv2.LINE_AA)
                images.append(z)
            strips.append(np.hstack(images))
        file=out/('legAstraDense'+title+'.png')
        assert cv2.imwrite(str(file),np.vstack(strips))
        print(file,flush=True)


def run(a,r,opt):
    patches=folder(opt.tag,a.who)if opt.tag else None
    if patches:
        for file in sorted(patches.glob('*.npz')):apply_patch(a,file)
    out=folder(opt.out,a.who)
    rows=np.unique(np.concatenate([np.arange(i-8,j+9)for i,j in WINDOWS]))
    m,w=motion(a,r,rows)
    links,root,axes=local_axes(a,m)
    ids=np.flatnonzero((mask(a,'Left')|mask(a,'Right'))&(a.p[:,1]<a.hy-.08))
    _,f=graph(a,ids)
    X=a.p[ids]
    L=X[:,0]>0.
    names,group=classify(a,ids)
    body=Live(a,ids,True)
    seq=[body.pose(m[i:i+12],w[i:i+12])for i in range(0,len(m),12)]
    world,N=[np.concatenate(x)for x in zip(*seq)]
    surfs=pair_mesh(X,f,L)
    hits=[crossings(p,surfs)for p in world]
    chart(a,r,rows,X,f,L,world,N,links,root,axes,hits,out,opt)
    report=[]
    points={}
    for s,sel in zip(SIDES,(L,~L)):
        mid=a.head(s+'Foot')[2]
        toe=a.head(s+'ToeBase')[2]
        sole=(X[:,1]<.047)&sel
        regions={'sole':sole,'heel':sole&(X[:,2]<mid+.021),
                 'ball':sole&(X[:,2]>toe-.036)&(X[:,2]<toe+.026),'tips':sole&(X[:,2]>=toe+.026)}
        points[s]={k:world[:,idx,1].min(1)*1000. for k,idx in regions.items()}
    for lo,hi in WINDOWS:
        window=np.flatnonzero((rows>=lo-6)&(rows<=hi+6))
        core=np.flatnonzero((rows>=lo)&(rows<=hi))
        peak=core[np.argmax([len(hits[k])for k in core])]
        rec={'range':[lo,hi],'peak':int(rows[peak]),'label':r.name(int(rows[peak])),'samples':[]}
        print(a.who,lo,hi,'peak',rows[peak],rec['label'],flush=True)
        for k in window:
            g=hits[k]
            parts=Counter()
            if len(g):
                for x,y in zip(group[g[:,0]],group[g[:,2]]):
                    parts['-'.join(sorted([names[x],names[y]]))]+=1
            loc=lambda x:np.round(1000.*axes[k]@x,2).tolist()
            frame=dict(row=int(rows[k]),hits=len(g),parts=dict(parts),
                ankleDelta=loc(links['LeftFoot'][k]-links['RightFoot'][k]),
                toeDelta=loc(links['LeftToeBase'][k]-links['RightToeBase'][k]),
                kneeDelta=loc(links['LeftLeg'][k]-links['RightLeg'][k]))
            for s in SIDES:
                info={key:round(float(x[k]),2)for key,x in points[s].items()}
                info.update(ankle=loc(links[s+'Foot'][k]-root[k]),
                    toe=loc(links[s+'ToeBase'][k]-root[k]),
                    knee=loc(links[s+'Leg'][k]-root[k]),
                    ankleStep=loc(.5*(links[s+'Foot'][k+1]-links[s+'Foot'][k-1])),
                    toeStep=loc(.5*(links[s+'ToeBase'][k+1]-links[s+'ToeBase'][k-1])))
                frame[s]=info
            if len(g):
                focus=world[k,np.unique(g)].mean(0)
                frame['atAnkle']=loc(focus-links['LeftFoot'][k])
                frame['heightMm']=round(float(focus[1]*1000.),2)
                if k==peak or opt.all:
                    frame['clearance']=detail(X,f,L,world[k],g,axes[k],{name:v[k]for name,v in links.items()},a)
            if k in [core[0]-3,core[0],peak,core[-1],core[-1]+3]:
                print(rows[k],len(g),dict(parts.most_common(2)),'dankle',np.rint(frame['ankleDelta']).astype(int),
                    'sole',round(frame['Left']['sole']),round(frame['Right']['sole']),
                    'step',np.rint(frame['Left']['ankleStep']).astype(int),np.rint(frame['Right']['ankleStep']).astype(int),flush=True)
            if 'clearance'in frame:print('rays',frame['clearance']['nearestXZmm'],frame['clearance']['byAxisMm'],flush=True)
            rec['samples'].append(frame)
        report.append(rec)
        (out/'legAstraDenseCrossing.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    parser=parse()
    parser.add_argument('--out',default='Steps')
    parser.add_argument('--tag',default='Ready')
    parser.add_argument('--px',type=int,default=255)
    parser.add_argument('--aa',type=int,default=1)
    parser.add_argument('--all',action='store_true')
    opt=parser.parse_args()
    for who in opt.who:
        a,r=asset(who)
        run(a,r,opt)
        del a,r
        gc.collect()
