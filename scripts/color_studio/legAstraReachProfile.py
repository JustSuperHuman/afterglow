"""Pose-only diagnostics for distant leg and torso intersections in set145."""
from astraleg_densepack import *
from survey_live import groups as survey
from studio import Model,position

SOURCE='raised148'
BANK='set145'
SCAN='raised148-set145-all149'

def path(tag,who=None):
    p=W/('legAstraReach'+tag)
    if who:p=p/who
    p.mkdir(exist_ok=True,parents=True)
    return p

def read(who):
    with np.load(W/'metrics'/f'{who}-{SCAN}.npz')as src:
        selection=(survey(src)=='leg / trunk')&(src['span']>135.)
        parts=src['parts'][src['pair'][selection]]
        out={k:src[k][selection]for k in ('rows','iv','span')}
        out.update(side=np.array([s[0]for s in parts[:,0]]),part=parts[:,0],labels=src['labels'],coverage=len(src['indices']))
    return out

def anchors(a,m,side):
    sign=1. if side=='Left'else -1.
    def point(name):
        i=a.idx[name]
        return 1000.*position(m[:,i],a.jp[i])
    hip=point(side+'UpLeg')
    knee=point(side+'Leg')
    foot=point(side+'Foot')
    toes=point(side+'ToeBase')
    opposite='Right'if sign>0 else 'Left'
    other=point(opposite+'Foot')
    toe2=point(opposite+'ToeBase')
    mid=point('Hips')
    clav=point('Spine2')
    lat=norm(point('LeftUpLeg')-point('RightUpLeg'))
    up=norm(clav-mid)
    fw=norm(np.cross(lat,up))
    left=norm(np.cross(up,fw))
    basis=np.stack([left*sign,up,fw],1)
    def local(v):
        return np.einsum('nij,nj->ni',basis,v)
    unit=norm(knee-hip)
    return dict(hip=hip,knee=knee,foot=foot,toes=toes,other=other,toe2=toe2,mid=mid,clav=clav,
                side=local(hip-mid),basis=basis,thigh=local(unit),drift=local(knee-mid),
                shin=local(norm(foot-knee)),root=local(norm(foot-hip)),
                bend=np.rad2deg(np.arccos((norm(knee-hip)*norm(foot-knee)).sum(1).clip(-1.,1.))))

def windows(d,side):
    select=d['side']==side[0]
    rows=d['rows'][select]
    ix,c=np.unique(rows,return_counts=True)
    out=[]
    for group in np.split(ix,np.flatnonzero(np.diff(ix)>3)+1):
        if not len(group):continue
        n=c[np.isin(ix,group)]
        use=select&np.isin(d['rows'],group)
        out.append((int(group[0]),int(group[-1]),int(group[n.argmax()]),int(sum(n)),float(d['span'][use].max())))
    return out

def run(who):
    d=read(who)
    a=Model(who,SOURCE,weld=False)
    r=Reader(a,BANK)
    print(who,'samples',d['coverage'],'matched',len(d['rows']),'hips',a.hy,'chest',a.hh,flush=True)
    assert len(d['labels'])==len(r.store)
    for side in SIDES:
        zz=windows(d,side)
        rows=np.array([x[2]for x in zz])
        if not len(rows):continue
        m=r.matrices(rows)
        data=anchors(a,m,side)
        for i,(lo,hi,j,n,span)in enumerate(zz):
            here=d['rows']==j
            v=a.P[d['iv'][here]]
            parts=np.stack([v[:,:2].mean(1),v[:,2:].mean(1)],1)
            low=parts[:,:,1].min(1)
            high=parts[:,:,1].max(1)
            bind=np.array([low.min(),low.mean(),high.mean(),high.max()])-a.hy
            p=[data[k][i,1]for k in ('foot','toes','other','toe2')]
            print(side[0],lo,hi,j,r.name(int(j)),n,int(span),'bind',np.round(bind*1.e3).astype(int),
               'thigh',np.round(data['thigh'][i],3),'knee',data['drift'][i].round().astype(int),
               'bend',int(data['bend'][i]),'foot Y',np.round(p).astype(int),flush=True)
    del a,r
    gc.collect()

if __name__=='__main__':
    for who in TAG:run(who)
