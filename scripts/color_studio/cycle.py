"""Roll off capture jitter, close the cycle and pin the external contacts.

Each orientation is projected to SO(3), then joint positions are rebuilt
from the parent bones. The wrist and foot contacts are solved afterwards.
"""
from line_of_pull import *
from hands import articulate
from setlist import programs
from types import SimpleNamespace

def periodic(raw,sigma):
    # The source's last pose is a second sample of the first beat.
    from scipy.interpolate import CubicSpline
    val=gaussian_filter1d(raw[:-1],sigma,axis=0,mode='wrap')
    i=np.arange(len(val),dtype=float)
    x=np.where(i<=len(val)/2,i,i-len(val))
    t=i-x*np.exp(-(x/4.4)**2)
    val=CubicSpline(np.arange(len(raw)),np.concatenate([val,val[:1]]),bc_type='periodic')(t)
    return np.concatenate((val,val[:1]))

def smooth_rot(raw,sigma):
    V=periodic(raw,sigma)
    u,d,v=np.linalg.svd(V)
    R=u@v
    assert np.min(np.linalg.det(R))>.999
    return R

def bone_pose(a,m,sigma):
    p=position(m,a.jp)
    result=m.copy()
    result[:,:,:3,:3]=smooth_rot(m[:,:,:3,:3],sigma)
    for j,parent in enumerate(a.parents):
        if parent<0:base=periodic(p[:,j],sigma)
        else:base=position(result[:,parent],a.jp[j])
        result[:,j,:3,3]=base-result[:,j,:3,:3]@a.jp[j]
    return result

def reset(a,m,s,goal,guide=None):
    A,B,C=[segment(a,m,s+z)for z in ('UpLeg','Leg','Foot')]
    E,D=chain(A,B,C,goal,guide)
    update(a,m,s+'UpLeg',arc(norm(B-A),norm(E-A)),A)
    update(a,m,s+'Leg',arc(norm(C-B),norm(D-E)),E)
    m[:,:,:3,3][:,subtree(a,s+'Foot')]+=(D-C)[:,None]
    return np.linalg.norm(goal-D,axis=1)

def solve_feet(a,m,old,sigma,slug):
    goal=[]
    for s in SIDES:
        ankle=segment(a,old,s+'Foot')
        goal.append(periodic(ankle,sigma))
    # Leave some flexion even if widening the stance makes the original ankle
    # unreachable. The contact moves vertically at the hips first.
    slack=[]
    for g,s in zip(goal,SIDES):
        A,B,C=[segment(a,m,s+z)for z in ('UpLeg','Leg','Foot')]
        l1=np.linalg.norm(A-B,axis=1);l2=np.linalg.norm(C-B,axis=1)
        d=4.5 if slug in ('lunge','switch')else 4.1
        total2=l1*l1+l2*l2+2*l1*l2*np.cos(np.radians(d))
        delta=g-A
        limit=np.sqrt(np.maximum(.0001,total2-delta[:,0]**2-delta[:,2]**2))
        slack.append(A[:,1]-g[:,1]-limit)
    lower=np.maximum(*slack)
    adjust=.5*(lower+np.hypot(lower,.00065))
    m[:,:,:3,3][:,:,1]-=adjust[:,None]
    for g,s in zip(goal,SIDES):
        error=reset(a,m,s,g)
        assert error.max()<.0004,(slug,s,error.max())
    return adjust

def attach_db(a,m,gear,old,prop,slug,opt):
    for i,s in enumerate(SIDES):
        hand=a.idx[s+'Hand']
        T=np.linalg.inv(old[:,hand])@prop[:,i]
        old_axis=hand_axis(a,m,s)
        raw=segment(a,m,s+'Hand')
        fore=norm(raw-segment(a,m,s+'ForeArm'))
        # Bring the handle closer to the forearm line. Shoulder width and
        # grip centres are independent, so the plates come with the hand.
        t={'squat':.42,'wide':.47,'curl':.14,'press':.21,'arnold':.29}.get(slug,.12)*opt.wrist
        R=arc(old_axis,norm((1.-t)*old_axis+t*fore))
        rotate_at(m,subtree(a,s+'Hand'),R,raw)
        # The calibrated centre in hand space is constant within float error.
        local=T.copy()
        local[:,:3,3]=periodic(T[:,:3,3],2.5)
        local[:,:3,:3]=smooth_rot(T[:,:3,:3],2.5)
        gear[:,i]=m[:,hand]@local

def attach_bar(a,m,gear,old,prop,sigma,slug,opt):
    gear[:,0,:3,:3]=smooth_rot(prop[:,0,:3,:3],sigma)
    gear[:,0,:3,3]=periodic(prop[:,0,:3,3],sigma)
    if slug=='deadlift':
        floor=prop[0,0,1,3]
        phase=np.linspace(0,1,len(m))
        gear[:,0,1,3]-=(gear[0,0,1,3]-floor)*np.cos(np.pi*phase)**8
        gear[:,0,1,3]=np.maximum(gear[:,0,1,3],floor)
    # Old bar rotations are a constant shaft with a varying wrist roll.
    fixed=[]
    for i,s in enumerate(SIDES):
        hand=a.idx[s+'Hand']
        rel=np.linalg.inv(old[:,hand])@prop[:,0]
        T=rel.copy()
        T[:,:3,3]=periodic(T[:,:3,3],sigma)
        T[:,:3,:3]=smooth_rot(T[:,:3,:3],sigma)
        want=gear[:,0]@np.linalg.inv(T)
        C=segment(a,m,s+'Hand')
        rotate_at(m,subtree(a,s+'Hand'),want[:,:3,:3]@m[:,hand,:3,:3].swapaxes(-1,-2),C)
        fixed.append(position(want,a.jp[hand]))
        miss=reach(a,m,s,position(want,a.jp[hand])-C)
        if np.linalg.norm(miss,axis=1).max()>.0001:
            print('pre-fit bar miss',s,np.linalg.norm(miss,axis=1).max()*1e3,flush=True)
    if slug=='row':
        row(a,m,opt.row,gear,opt.lead)
    elif slug=='deadlift':
        deadlift(a,m,opt.deadlift,gear,opt.depth,fixed)

def solve_controls(a,slug,data,opt):
    old=data['mat']
    sigma=opt.sigma*{'lunge':1.24,'switch':1.24,'wide':1.13,'arnold':1.13,'deadlift':1.06}.get(slug,1.)
    m=bone_pose(a,old,sigma)
    gear=data['gear'].copy()
    solve_feet(a,m,old,sigma,slug)
    bar=len(data['kit'])==1
    if bar:attach_bar(a,m,gear,old,data['gear'],sigma,slug,opt)
    elif len(data['kit'])==2:attach_db(a,m,gear,old,data['gear'],slug,opt)
    if len(data['kit']):
        config=np.load(W/'work'/opt.grips/a.who/'grips.npz')
        key=2*int(bar)
        for i,s in enumerate(SIDES):articulate(a,m,s,np.broadcast_to(config['values'][key+i],(len(m),5,3,3)))
    profile={k:v for k,v in a.profile.items() if k!='Thumb'}
    m=helper_rotations(a,m,profile)
    data['mat']=m;data['gear']=gear
    data['w']=np.stack([a.weights(f)for f in m])
    return data

def soles(a,data):
    # Height after the actual, frequency-dependent blend of the foot keys.
    if not hasattr(a,'sole_ids'):
        a.sole_ids=np.flatnonzero((a.p[:,1]<.096)&(a.first<a.offsets[4]))
        a.soles=Skin(a,a.sole_ids,normals=False,device='cpu')
        a.isleft=a.p[a.sole_ids,0]>0
    parts=[]
    for j in range(0,len(data['mat']),20):
        q=a.soles.evaluate(data['mat'][j:j+20],data['w'][j:j+20],False)[0]
        parts.append(to_np(q)[:,:,1])
    h=np.concatenate(parts)
    return np.stack([h[:,sel].min(1)for sel in [a.isleft,~a.isleft]],axis=1)

def ground(a,data):
    height=soles(a,data)
    correction=-.00039-height
    if np.max(abs(correction))<.00021:return height
    m=data['mat']
    # Adjust the two leg chains only. Neither hand nor prop can move here.
    for s,delta in zip(SIDES,correction.T):
        C=segment(a,m,s+'Foot')
        goal=C+np.array([0.,1.,0.])*delta[:,None]
        reset(a,m,s,goal)
    profile={k:v for k,v in a.profile.items() if k!='Thumb'}
    data['mat']=helper_rotations(a,m,profile)
    data['w']=np.stack([a.weights(f)for f in data['mat']])
    return soles(a,data)

def run(opt):
    assert opt.base!=opt.output
    for who in ([opt.who]if opt.who else PAIR):
        a=ready(who,opt.tag)
        src=W/'perform'/opt.base/who
        dst=W/'perform'/opt.output/who
        dst.mkdir(exist_ok=True,parents=True)
        for file in src.glob('*.glb'):shutil.copyfile(file,dst/file.name)
        for slug in opt.slugs or ['curl','wide','row','press','squat','lunge','switch','arnold','deadlift','twist']:
            data=solve_controls(a,slug,dict(np.load(src/(slug+'.npz'))),opt)
            heights=ground(a,data)
            m=data['mat']
            p=position(m,a.jp)
            err=1000*np.max(abs(np.diff(p[[0,-1]],axis=0)))
            print(who,slug,'floor',np.round([heights.min()*1000,heights.max()*1000],2),'loop mm',round(err,4),flush=True)
            np.savez(dst/(slug+'.npz'),**data)
        del a

if __name__=='__main__':
    torch.set_num_threads(6)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('output')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--base',default='show120')
    p.add_argument('--grips',default='grasp1')
    p.add_argument('--slugs',nargs='+')
    p.add_argument('--sigma',type=float,default=2.63)
    p.add_argument('--wrist',type=float,default=1.)
    p.add_argument('--row',type=float,default=.91)
    p.add_argument('--deadlift',type=float,default=.92)
    p.add_argument('--lead',type=float,default=.012)
    p.add_argument('--depth',type=float,default=-.023)
    run(p.parse_args())
