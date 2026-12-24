"""Inspect hip fold depth against knee-pole and lateral stance changes.
Test actual skinned triangles. In the final profile, use smooth pose-space
bumps shared across both sides so playback is independent of clip time.
"""
from fold_lab import *
import step_reach
from threadpoolctl import threadpool_limits

CASES={'mr-color':[26079,30881,36696,37785,38669],
       'ms-color':[21485,25952,26081,26107,30886]}
def prepare(a,m,foot,trunk):
    return chain(a,aligned(a,m,foot),dict(field=trunk))
def apply(a,m,foot,effort):
    y=step_arc.place(a,m,effort)
    if foot.get('swing'):y=step_reach.apply(a,y,foot['swing'])
    return helper_rotations(a,y,{k:v for k,v in a.profile.items() if k!='Thumb'},copy=False)

def test(a,o):
    rows=o.rows or CASES[a.who]
    raw=Reader(a,'dense0')
    foot=stride_space.read(a,o.foot)
    m=prepare(a,raw.matrices(rows),foot,o.trunk)
    base=step_arc.out(a,m,foot['cross'])
    limits=np.array(foot['cross']['limit'])
    # One component can move at a time. The pole turns about the axis through
    # the ankle and hip so it can rotate without any change to support.
    v=np.array([-.8,-.5,-.3,-.16,-.07,.07,.16,.3,.5,.8])
    types=[(j,k)for k in (3,0,2)for j in [0,1]]
    change=np.zeros((len(types),len(v),2,5))
    for i,(j,k) in enumerate(types):
        change[i,:,j,k]=v*(np.array([.53,.27,.245,.5,.25])[k])
    all_=np.concatenate([np.zeros((1,2,5)),change.reshape(-1,2,5)])
    y=np.repeat(m,len(all_),0)
    z=np.arctanh((base/limits).clip(-.999999,.999999))[:,None]
    effort=np.tanh(z+all_[None])*limits
    x=apply(a,y,foot,effort.reshape(-1,2,5))
    capture=Reader(a,'set163').matrices(rows)
    joints=[a.idx[s+k]for s in SIDES for k in ['UpLeg','Leg','Foot','ToeBase']]
    print('precheck',abs(capture[:,joints]-x[::len(all_),joints]).max(),flush=True)
    pts=position(x[:,joints],a.jp[joints]).reshape(len(rows),len(all_),-1,3)*1000.
    delta=np.linalg.norm(pts-pts[:,:1],axis=-1)
    surface=Folds(a)
    t0=time.monotonic()
    hits=surface.count(x,span=55.).reshape(len(m),len(all_),-1)
    print('sweep',len(x),'seconds',round(time.monotonic()-t0,1),flush=True)
    for i,r in enumerate(rows):
        print(r,raw.name(r),'base',hits[i,0].tolist(),'min height',np.minimum(pts[i,0,[2,6],1],pts[i,0,[3,7],1]).round(1),flush=True)
        for t,(j,k)in enumerate(types):
            ids=np.arange(1+t*len(v),1+(t+1)*len(v))
            stat=hits[i,ids]
            cost=stat[:,0]+2.*stat[:,1]+abs(v)
            best=ids[np.argmin(cost)]
            if stat[:,0].min()>=hits[i,0,0] and stat[:,1].min()>=hits[i,0,1]:continue
            print('  ',SIDES[j][0]+str(k),'best',np.round((effort[i,best]-base[i])[j,k],4),'K,F',delta[i,best,j*4+1:j*4+3].round(1),'hits',stat[:,0].tolist(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    p.add_argument('--rows',nargs='+',type=int)
    p.add_argument('--foot',default='line160')
    p.add_argument('--trunk',default='arc162')
    p.add_argument('--tag',default='pilotRig169')
    o=p.parse_args()
    set_num_threads(4);torch.set_num_threads(3)
    with threadpool_limits(1,user_api='blas'):
        for who in o.who:test(Model(who,o.tag),o)
