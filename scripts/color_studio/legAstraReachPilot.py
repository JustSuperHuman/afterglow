"""Read-only trial of an airborne leg swing about the anatomical hip pivot."""
from legAstraReachProfile import *
from body_check import classify
from grounded import subtree
from posture import around
from motion import helper_rotations
from studio import rotvec
from clay import render,vertex_normals


def norm1(v):
    return np.linalg.norm(v,axis=-1)


def change(a,m,w,side,axis,angle):
    """Turn one FK branch. Use the same helper and morph evaluation as the importer."""
    active=np.flatnonzero(abs(angle)>1.e-7)
    if not len(active):return m,w
    y=m.copy()
    hi=a.idx[side+'UpLeg']
    pivot=position(m[active,hi],a.jp[hi])
    air=np.array(subtree(a,side+'UpLeg'))
    assert hi in air
    R=rotvec(axis[active]*np.deg2rad(angle[active])[:,None])
    around(m,y,active,air,R,pivot,np.zeros_like(pivot))
    # Re-evaluate only the moving leg helper bones. The other branches
    # are already present in the captured matrices.
    settings={k:a.profile[k]for k in ('bendPlane','Thigh','Calf')if k in a.profile}
    helpers=helper_rotations(a,y[active],settings,groups=['Thigh','Calf'])
    y[active[:,None],air]=helpers[:,air]
    u=w.copy()
    # No manual weighting. Compute standard driven values from the new joint pose.
    u[active]=np.stack([a.weights(row)for row in y[active]])
    return y,u


def direction(a,m,side,out=0.,forward=0.):
    data=anchors(a,m,side)
    outward,up,fw=data['basis'].transpose(1,0,2)
    d=norm(data['knee']-data['hip'])
    goal=-up+np.asarray(out)[...,None]*outward+np.asarray(forward)[...,None]*fw
    return norm(np.cross(d,goal))


class Contact:
    """Use scan_poses' first-vertex region rule and edge/triangle tests in both directions."""
    def __init__(self,a,side,other='torso',whole=False):
        mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
        if other=='other':mask|=a.first<a.offsets[1]
        ids=np.flatnonzero(mask)
        names,fields=classify(a,ids)
        labels=names[fields].copy()
        labels[a.first[ids]<a.offsets[1]]='head'
        primary=[side[0]+s for s in ['hip','thigh','knee']]
        if whole:primary.extend([side[0]+s for s in ['shin','ankle','toes']])
        mine=np.isin(labels,primary)
        if other=='fold':mine=opposite=labels==side[0]+'hip'
        elif other=='torso':opposite=labels=='trunk'
        elif other=='upper':opposite=np.array([v[1:]in ('shoulder','upper','elbow','forearm','hand')for v in labels])
        else:opposite=~mine
        _,full=graph(a,ids)
        edges=np.unique(np.sort(np.vstack([full[:,[0,1]],full[:,[1,2]],full[:,[2,0]]]),axis=1),axis=0)
        left=full[mine[full[:,0]]];right=full[opposite[full[:,0]]]
        e0=edges[mine[edges[:,0]]];e1=edges[opposite[edges[:,0]]]
        region=np.unique(np.r_[left.ravel(),right.ravel(),e0.ravel(),e1.ravel()])
        self.ids=ids[region]
        self.tags=labels[region]
        lut=np.full(len(ids),-1)
        lut[region]=np.arange(len(region))
        self.bind=a.p[self.ids]
        jobs=[(left,e1)]if other=='fold'else [(left,e1),(right,e0)]
        self.trials=[Surface(self.bind,lut[t],lut[e])for t,e in jobs]
        self.pose=Live(a,self.ids)
        self.side=side
        self.name=other

    def report(self,q):
        result=[]
        for mesh in self.trials:
            hitpairs,pairs=record(q,mesh.edges,mesh.f,mesh.nodes,3600)
            assert hitpairs.max()<=3600
            frame,cell=np.where(np.arange(3600)[None,:]<hitpairs[:,None])
            e,t=pairs[frame,cell].T
            iv=np.column_stack([mesh.edges[e],mesh.f[t]])
            point=self.bind[iv]
            span=1000.*norm1(point[:,:2].mean(1)-point[:,2:].mean(1))
            valid=span>135.
            result.append((frame[valid],span[valid],iv[valid]))
        ids,size,iv=[np.concatenate(arr)for arr in zip(*result)]
        return ids,size,iv

    def eval(self,m,w,batch=10):
        counts=np.zeros((len(m),4),int)
        peak=np.zeros(len(m))
        for j in range(0,len(m),batch):
            sl=slice(j,j+batch)
            q=self.pose.pose(m[sl],w[sl])
            frame,span,iv=self.report(q)
            for l,bound in enumerate([135.,260.,350.,500.]):
                counts[sl,l]=np.bincount(frame[span>bound],minlength=len(q))
            np.maximum.at(peak,frame+j,span)
        return counts,peak


def gate(data):
    # Distinguish a high free foot from a supporting leg on a tilted pelvis.
    lift=np.minimum(data['foot'][:,1]-data['other'][:,1],data['toes'][:,1]-data['toe2'][:,1])
    height=np.minimum(data['foot'][:,1],data['toes'][:,1])
    return step((lift-100.)/185.)*step((height-75.)/126.)


def pilot(a,r,d,side,opt):
    allwindows=windows(d,side)
    peaks=np.array([w[2]for w in allwindows])
    if not len(peaks):return
    m,w=motion(a,r,peaks)
    ankle=gate(anchors(a,m,side))
    yes=ankle>.99
    rows=peaks[yes]
    print(side,'active peaks',rows,flush=True)
    if not len(rows):return
    watch=Contact(a,side)
    counts,spans=watch.eval(m,w)
    expected=np.array([((d['rows']==i)&(d['side']==side[0])).sum()for i in peaks])
    print(side,'source',expected,'direct',counts[:,0],'samples',len(watch.ids),flush=True)
    m=m[yes];w=w[yes]
    summary=[]
    files=path(opt.out,a.who)
    for out in opt.lateral:
        t=time.monotonic()
        angled=np.array([0.,*opt.angle])
        K=len(angled)
        action=np.tile(angled,len(m))
        orig=m.repeat(K,axis=0)
        coeff=w.repeat(K,axis=0)
        R=direction(a,orig,side,out)
        y,u=change(a,orig,coeff,side,R,action)
        hits,distance=watch.eval(y,u)
        data=hits[:,0].reshape(-1,K)
        measurement=distance.reshape(-1,K)
        for row,cnt,mx in zip(rows,data,measurement):
            summary.append(dict(row=int(row),lateral=float(out),angles=angled.tolist(),
                hits=cnt.tolist(),peak=np.round(mx,2).tolist()))
        print(a.who,side,'lateral',out,'elapsed',round(time.monotonic()-t,2),'angles',angled,flush=True)
        for row,cnt in zip(rows,data):print(int(row),cnt,flush=True)
        (files/f'legAstraReachPilot{side}.json').write_text(json.dumps(summary,indent=2))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',choices=list(TAG),default=list(TAG))
    p.add_argument('--side',nargs='+',choices=SIDES,default=SIDES)
    p.add_argument('--out',default='Pilot')
    p.add_argument('--lateral',type=float,nargs='+',default=[0.,.58,1.4,5.5])
    p.add_argument('--angle',type=float,nargs='+',default=[3.,6.,9.,12.,15.,18.,21.,24.,27.])
    opt=p.parse_args()
    for who in opt.who:
        a=ready(who,SOURCE)
        r=Reader(a,BANK);d=read(who)
        for side in opt.side:pilot(a,r,d,side,opt)
        del a,r,d
        gc.collect()


if __name__=='__main__':main()
