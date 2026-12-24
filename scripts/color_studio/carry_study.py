"""Measure the speed of clearance corrections on untouched source timestamps."""
from dense_prepare import *
from arm_smoothness import size
from shoulder_path import frames,calibrated
from girdle import set_profile
from arm_field import read,contact
from copy import deepcopy
import torch
J=[9.2,.25,121.,7.,.14,12.,72.,68.]
VARIANTS={
    'plain':(J,[.97,187.,.57],None),
    'guard':(J,[.97,187.,.57],'calm'),
    'safe':(J,[.97,187.,.57],'calmer'),
    'soft2':([9.2,.26,136.,7.,.14,17.,68.,107.],[.94,245.,.61],'restful'),
    'mild':([10.,.25,155.,7.,.14,25.,61.,93.],[.9,251.,.56],'calm'),
    'protect':([10.,.33,188.,6.,.14,25.,75.,118.],[.91,212.,.68],'calm'),
    'mild2':([11.,.25,165.,8.,.14,32.,64.,96.],[.92,220.,.79],'calm'),
    'roll':([10.,.25,155.,7.,.14,25.,61.,93.],[.90,251.,.56],'round'),
    'press':([10.,.25,155.,7.,.14,25.,61.,93.],[.90,251.,.56,211.,.24],'round'),
    'contour':([10.,.30,165.,8.,.14,25.,71.,107.],[.94,248.,.61,279.,.32],'round'),
    'rub':([10.,.33,188.,6.,.14,25.,75.,118.],[.91,212.,.68,250.,.33],'round'),
    'seam':([11.,.25,165.,8.,.14,32.,64.,96.],[.92,220.,.79,289.,.4],'round'),
    'follow':([11.5,.28,165.,7.,.14,34.,68.,131.],[.92,235.,.79,329.,.43],'round'),
    'firm2':([10.,.25,128.,7.,.14,19.,55.,89.],[.90,191.,.56,255.,.23],'round'),
    'base':(J,None,'soft'),
    'carry':(J,[1.,175.,.37],'soft'),
    'lift':([9.2,.25,87.,10.,.14,11.,57.,47.],[.92,166.,.55],'soft'),
    'firm':([9.2,.25,145.,6.,.14,12.,88.,99.],[.96,170.,.33],'soft'),
    'care':([9.2,.32,174.,5.,.14,15.,99.,115.],[.86,218.,.53],'soft'),
    'easy':([9.2,.35,210.,4.,.14,16.,122.,151.],[.95,201.,.76],'soft'),
    'free':([9.2,.34,240.,4.,.14,18.,165.,215.],[.98,248.,.77],'soft'),
    'direct':([9.2,.22,240.,2.,.14,18.,170.,265.],[.91,210.,.87],'soft'),
}
def keypoints(a,m):
    f=[frames(a,s,m)for s in SIDES]
    return np.stack([np.stack([q[c]for c in 'AEH'],1) for q in f],1)

def prepare(a,r):
    # Include both the known worst movements and a uniform holdout.
    path=W/'metrics'/f'{a.who}-pace124{a.who[:2]}-set123-timing.npz'
    if path.exists():
        s=np.load(path)
        v=(s['acc'].max((1,2))+s['speed'].max((1,2))*.33)*s['interior']
        worst=np.argsort(-v)[:650]
    else:worst=[]
    critical=np.load(W/'metrics'/(a.who+'-urgent119.npz'))['rows']
    rows=np.unique(np.r_[worst,critical[::2],np.arange(11,len(r.store),53),
        47174,16413,62490,45976,48136,2912,53190,10021,18189,54032,31200,62491,53550]).astype(int)
    prev=r.adjacent();nxt=np.argsort(prev)
    q,ij=np.unique(np.stack((prev[rows],rows,nxt[rows]),axis=1),return_inverse=True)
    m=r.matrices(q);raw=keypoints(a,m)
    y=swivel(a,m,read_net(a,'swivel50'))
    import stride_space
    y=stride_space.fit(a,y,'footing66')
    y=chain(a,y,dict(field='field57'))
    return y,rows,ij.reshape(-1,3),raw

def run(a,o):
    r=Reader(a,'dense0')
    m,rows,index,ref=prepare(a,r)
    t=time.monotonic()
    orig=deepcopy(a.profile)
    b=read(a,o.field)
    print(a.who,len(rows),'middle samples',len(m),'frames',flush=True)
    for label in o.versions:
        a.profile=deepcopy(orig)
        settings,carry,level=VARIANTS[label]
        p=set_profile(a,'soft',settings,level,carry)
        y=conditioned(a,m,p)
        y=wrists(a,y,p['MotionFit'][1])
        y=contact(a,y,b)
        delta=keypoints(a,y)-ref
        L,C,R=(delta[index[:,i]]for i in range(3))
        accel=size(R-2.*C+L)
        speed=size(R-L)*.5
        flat=lambda z:np.percentile(z.reshape(-1,3),[95,99,100],axis=0).T.round(1).tolist()
        par=dict(rows=p['ShoulderField'],smooth=p['ShoulderSettings'][0][0],network=p['ShoulderDetail'],bound=p['ShoulderSettings'][0][1])
        v0=[calibrated(frames(a,s,y[index[:,1]]),par,sign,.14)[0] for s,sign in zip(SIDES,[1,-1])]
        v=np.stack(v0,1)
        print(label,'acc',flat(accel),'speed',flat(speed),'change',flat(size(C)),'envelope',np.sum(v<-3),np.sum(v<1.),np.round(v.min(),1),flush=True)
        i=np.argsort(-accel.max((1,2)))[:8]
        print('high',rows[i], 'elapsed',round(time.monotonic()-t,1),flush=True)
        dest=W/'metrics'/f'{a.who}-{o.label}-{label}-carry.npz'
        np.savez(dest,rows=rows,acc=accel,speed=speed,delta=C,margin=v)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('label')
    p.add_argument('--who',default='mr-color');p.add_argument('--field',default='soft108')
    p.add_argument('--versions',nargs='+',default=list(VARIANTS))
    o=p.parse_args()
    torch.set_num_threads(2)
    run(Model(o.who,'trial52',weld=False),o)
