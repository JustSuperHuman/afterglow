"""Continuous clearance pass for retargeted motion.

In thorax space, estimate the nearest chest/upper arm separation. When the
arm is inside that envelope, distribute a small correction between clavicle
protraction and arm swing. Recover the elbow plane and wrist target. This
never changes a bone length, the root trajectory, the hand orientation or
a digit's relative angles.
"""
from sleeve import *
from scipy.spatial.transform import Rotation

def multiply(R,v):
    return np.einsum('nij,nj->ni',R,v)

def dot(u,v):
    return (u*v).sum(-1)

def size(u):
    return np.sqrt(dot(u,u))

def shortest(v,d):
    v=norm(v);d=norm(d)
    q=np.column_stack((1.+dot(v,d),np.cross(v,d)))
    return skin.quat_mat(norm(q))

def level(x,c):
    return c*np.tanh(x/c)

def envelope(a,X,t=4.7):
    # Axes are expressed in a mirrored thorax frame for either side.
    shaft=X[:,0,None]*a['D'][:,None]+X[:,1,None]*a['Y'][:,None]+X[:,2,None]*a['Z'][:,None]
    u=a['A'][:,None]+shaft-X[:,3:6]
    k=np.column_stack((np.ones(len(X)),X[:,7:]))
    r=size(u*k).clip(.001)
    gap=r-X[:,6]
    g0=gap.min(1)
    e=np.exp((g0[:,None]-gap)/t)
    W=e.sum(1)
    grad=(e/(W[:,None]*r))[:,:,None]*(u*k*k)
    head=grad.sum(1)
    ga=np.cross(a['A']-a['O'],head)
    gb=np.cross(shaft,grad).sum(1)
    return g0-t*np.log(W),ga,gb

def calibrated(out,params,sign,gradient):
    gap,ca,ua=envelope(out,np.array(params['rows']),params['smooth'])
    if 'network' not in params:return gap,ca,ua
    J=np.column_stack(((out['A']-[181.,0.,0.])/65.,out['D'],out['Y']*.82,out['Z']*.82,np.broadcast_to(sign*.22,len(gap))))
    P=np.asarray(params['network'])
    value=np.tanh(J@P[:,1:-1].T+P[:,-1])
    r=np.tanh(value@P[:,0]/params['bound'])
    final=gap+params['bound']*r
    if not gradient:return final,ca,ua
    grad=(1.-r[:,None]**2)*(((1.-value**2)*P[:,0])@P[:,1:-1])
    ca+=gradient*np.cross(out['A']-out['O'],grad[:,:3]/65.)
    ua+=gradient*(np.cross(out['D'],grad[:,3:6])+.82*np.cross(out['Y'],grad[:,6:9])+.82*np.cross(out['Z'],grad[:,9:12]))
    return final,ca,ua

def transfer(data,params,goal=4.,clavicle=1.,cost=92.,passes=5,reach=.94,lock=0.,sign=1.,gradient=.50,damping=1.8,fade=0.,soft=21.,project=0.,girdle=None,corridor=None,carry=None):
    X=np.asarray(params['rows'])
    n=len(data['O'])
    I=np.broadcast_to(np.eye(3),(n,3,3)).copy()
    Ca=I.copy();Ua=I.copy()
    out={s:data[s].copy()for s in ['A','O','E','D','Y','Z','H']}
    if girdle:
        from girdle import Capsule
        guide=Capsule(data,girdle)
        Ca=guide.start
        out['A']=out['O']+multiply(Ca,data['A']-out['O'])
        out['E']=out['A']+(data['E']-data['A'])
    if corridor:
        from girdle import clearance
        Ua=orient(np.array([1.,0.,0.]),clearance(data,corridor))
        out['H']=data['A']+multiply(Ua,data['H']-data['A'])
        out['E']=out['A']+multiply(Ua,data['E']-data['A'])
        for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
    limit2=project**2
    if carry:
        # Near full extension, projecting a translated arm onto the old
        # wrist position folds the elbow about an unstable pole. Rotate
        # the gesture as a unit and allow the endpoint to slide radially.
        gain,spring,slide=carry[:3]
        base=out['H']-data['A']
        axis=norm(base)
        displacement=out['A']-data['A']
        radial=dot(axis,displacement)[:,None]*axis
        along=step((size(base)-205.)/259.)
        shift=along[:,None]**2*gain
        direction=base-(displacement-radial)*shift
        R=shortest(base,direction)
        Ua=R@Ua
        straight=step((dot(data['D'],norm(data['H']-data['E']))-.41)/.54)
        w=slide+(1.-slide)*straight
        moved=out['A']+multiply(R,base)
        out['H']=out['H']+(moved-out['H'])*w[:,None]
        out['E']=out['A']+multiply(Ua,data['E']-data['A'])
        for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
        limit2+=(spring*straight)**2
        if len(carry)>3:
            cosine=dot(data['D'],norm(data['H']-data['E']))
            folded=step((.05-cosine)/.73)
            limit2+=(carry[3]*folded)**2
            if len(carry)>4:
                reach=(1.-folded*carry[4])[:,None]
    targetHand=out['H'].copy()
    # The untwisted elbow plane must refer to the incoming arm, even if
    # restoring the shoulder pivot has already translated the upper arm.
    V=norm(data['H']-data['E'])
    stats={}
    for j in range(passes):
        gap,ca,ua=calibrated(out,params,sign,gradient)
        if j==0:stats['gap']=gap
        x=np.maximum(goal-gap,0.)
        # C1 around contact. The final few millimetres are taken up by skin.
        x=x*x/(x+damping)
        u=norm(out['H']-out['E'])
        hc=np.cross(out['A']-out['O'],u)
        hu=np.cross(out['E']-out['A'],u)
        # Penalize moving the target hand out of reach. Swing around this
        # constraint if the original elbow is nearly straight.
        bias=(dot(ca,hc)*clavicle+dot(ua,hu))/(dot(hc,hc)*clavicle+dot(hu,hu)+cost**2)
        ac=(ca-hc*bias[:,None])*clavicle
        au=ua-hu*bias[:,None]
        scalar=x/(dot(ca,ac)+dot(ua,au)+soft**2)
        dc=ac*scalar[:,None];du=au*scalar[:,None]
        def turn(delta,limit):
            u=size(delta).clip(1.e-11)
            return rotvec(delta*(level(u,limit)/u)[:,None])
        C=turn(dc,.108)
        U=turn(du,.078)
        Ca=C@Ca;Ua=U@Ua
        if girdle:Ca=guide.solve(Ca)
        out['A']=out['O']+multiply(Ca,data['A']-out['O'])
        out['E']=out['A']+multiply(Ua,data['E']-data['A'])
        if project:
            # Project back to the wrist-length constraint after every trial
            # increment. Both girdle and humerus share the correction, so
            # a straight elbow does not push the wrist off its target.
            forearm=size(data['H']-data['E'])
            for k in range(1+(j==passes-1)):
                axis=norm(targetHand-out['E'])
                arc=np.cross(out['A']-out['O'],axis)
                swing=np.cross(out['E']-out['A'],axis)
                error=size(targetHand-out['E'])-forearm
                correction=error/(clavicle*dot(arc,arc)+dot(swing,swing)+limit2)
                Ca=turn(arc*(clavicle*correction)[:,None],.09)@Ca
                if girdle:Ca=guide.solve(Ca)
                Ua=turn(swing*correction[:,None],.09)@Ua
                out['A']=out['O']+multiply(Ca,data['A']-out['O'])
                out['E']=out['A']+multiply(Ua,data['E']-data['A'])
        for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
    if fade:
        # Smooth the onset of pressure before recovering the wrist. The
        # response is stateless and therefore identical after a seek.
        gain=step((goal-stats['gap'])/fade)
        Ca=rotvec(Rotation.from_matrix(Ca).as_rotvec()*gain[:,None])
        Ua=rotvec(Rotation.from_matrix(Ua).as_rotvec()*gain[:,None])
        out['A']=out['O']+multiply(Ca,data['A']-out['O'])
        out['E']=out['A']+multiply(Ua,data['E']-data['A'])
        for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
    if lock:
        # Rotate the elbow toward the two-link IK circle about the original
        # wrist. The influence decays when that circle approaches a point.
        delta=targetHand-out['A']
        dist=size(delta).clip(1.e-7)
        n=norm(delta)
        upper=size(data['E']-data['A'])
        lower=size(data['H']-data['E'])
        parallel=(upper*upper+dist*dist-lower*lower)/(2.*dist)
        t=out['D']-n*dot(n,out['D'])[:,None]
        sine=np.sqrt(np.maximum(0.,1.-(parallel/upper)**2))
        exact=n*(parallel/upper).clip(-1.,1.)[:,None]+norm(t)*sine[:,None]
        k=lock*step(size(t)/.115)
        desired=norm(out['D']+k[:,None]*(exact-out['D']))
        align=shortest(out['D'],desired)
        Ua=align@Ua
        for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
        out['E']=out['A']+out['D']*upper[:,None]
    # Offload swing to humeral roll where there is a clear pole. Keep it
    # near zero at full extension to prevent elbow flips.
    forward=out['D']
    f=multiply(Ua,V)
    aim=norm(targetHand-out['E'])
    target=norm(f*(1.-reach)+aim*reach)
    axis=np.cross(f,target)
    x=dot(axis,forward)
    y=dot(f,target)-dot(f,forward)*dot(target,forward)
    spin=level(np.arctan2(x,np.maximum(y+.073,.065)),.32)
    U=orient(forward,spin)
    Ua=U@Ua
    f=multiply(U,f)
    B=shortest(f,target)@Ua
    out['H']=out['E']+multiply(B,data['H']-data['E'])
    for key in ('D','Y','Z'):out[key]=multiply(Ua,data[key])
    stats.update(after=calibrated(out,params,sign,gradient)[0],
        shift=size(out['A']-data['A']),elbow=size(out['E']-data['E']),
        hand=size(out['H']-data['H']),roll=np.rad2deg(spin))
    return Ca,Ua,B,out,stats

def modify(a,src,params,**kwargs):
    from grounded import subtree
    m=src.astype(float)
    statistics={}
    for side,sgn in zip(SIDES,[1.,-1.]):
        data=frames(a,side,m)
        C,U,B,out,stats=transfer(data,params,sign=sgn,**kwargs)
        statistics[side]=stats
        T=m[:,a.idx['Spine2'],:3,:3].copy()
        change=np.flatnonzero(stats['shift']+stats['elbow']>.00002)
        # Avoid numerical noise at untouched samples.
        D=T[change]*[sgn,1.,1.]
        arm,elbow,wrist=[a.idx[side+k]for k in ('Arm','ForeArm','Hand')]
        new={}
        for p in ('Shoulder','Arm','ForeArm','Hand'):
            i=a.idx[side+p]
            R=dict(Shoulder=C,Arm=U,ForeArm=B).get(p)
            r=(D@R[change]@D.swapaxes(1,2)) if R is not None else np.eye(3)
            target=position(m[change,a.parents[i]],a.jp[i])
            z=r@src[change,i,:3,:3]
            m[change,i,:3,:3]=z
            m[change,i,:3,3]=target-z@a.jp[i]
            new[p]=target
        delta=new['Hand']-position(src[change,wrist],a.jp[wrist])
        desc=np.array([k for k in subtree(a,side+'Hand')if k!=wrist])
        m[change[:,None],desc,:3,3]+=delta[:,None]
    m=helper_rotations(a,m,{k:v for k,v in a.profile.items() if k not in ['Thumb','Clearance']},copy=False)
    return m,statistics

def conditioned(a,m,profile):
    smooth,bound,goal,clavicle,cost,passes,gradient,damping,soft,project=profile['ShoulderSettings'][0]
    params=dict(smooth=smooth,bound=bound,rows=profile['ShoulderField'],network=profile['ShoulderDetail'])
    return modify(a,m,params,goal=goal,clavicle=clavicle,cost=cost,passes=int(passes),
        gradient=gradient,damping=damping,soft=soft,project=project,reach=1.,lock=0.,girdle=profile.get('Girdle',[None])[0],
        corridor=profile.get('Corridor',[None])[0],carry=profile.get('Carry',[None])[0])[0]

def assess(opt):
    torch.set_num_threads(3);set_num_threads(7)
    for who in ([opt.who] if opt.who else PAIR):
        a=ready(who,opt.tag)
        params=json.loads((W/'work'/opt.profile/f'{who}-envelope.json').read_text())
        m,w,l=bank(a,'palm2')
        fit=dict(np.load(W/'work'/'clavicle1'/(who+'-fit.npz')))
        rows=fit['rows'];n=fit['gap']
        opts=dict(project=opt.project,soft=opt.soft,damping=opt.damping,fade=opt.fade,gradient=opt.gradient,lock=opt.lock,goal=opt.goal,clavicle=opt.clavicle,cost=opt.cost,reach=opt.reach,passes=opt.passes)
        m1,stats=modify(a,m,params,**opts)
        w1=coefficients(a,m1,9)
        matrix={}
        for side,sign in zip(SIDES,[1,-1]):
            g=stats[side];s=g['gap']
            look=(fit['sign']==sign)&(rows>=0)
            test=rows[look]
            mask=np.array([q.startswith(('test/holdout/','secondary/capture/','secondary/reaches/'))for q in l])
            selected=mask&(s<opt.goal)
            affected=mask&(g['elbow']+g['shift']>.05)
            active=(rows[look]>=2538)&(fit['hits'][look]>0)
            before=test[active]
            shots=np.array([j for j,q in enumerate(l)if q.startswith(('palm2/','intermediate/'))])
            ix=np.unique(np.r_[before,np.where(selected)[0]])
            diagnostics=identify(a,'Shoulder',side,m1,w1,ix,depth=True)
            old=np.array([fit['hits'][look][active].sum(),len(before)])
            critical=[(k,v)for k,v in diagnostics.items() if v['span']>118.]
            def brief(k):return np.round(np.percentile(g[k][affected],[50,90,100]),2).tolist()
            print(who,side,'active',affected.sum(),'film',round(g['elbow'][shots].max(),3),'max raw',np.round(g['gap'].min(),2),
              'A/E/H',brief('shift'),brief('elbow'),brief('hand'),flush=True)
            print('broad rows',old.tolist(),'->',[sum(v['count']for k,v in critical),len(critical)],'local',len(diagnostics)-len(critical),
                'worst',sorted([(v['depth'],k,int(round(s[k])))for k,v in critical],reverse=True)[:5],flush=True)
            matrix[side]=diagnostics
        path=W/'metrics'/f'{who}-{opt.output}-motion.json'
        path.write_text(json.dumps(matrix))
        if opt.save:
            dst=W/'perform'/'battery'/opt.output
            dst.mkdir(exist_ok=True,parents=True)
            np.savez(dst/(who+'-long.npz'),mat=m1.astype('f'),w=w1.astype('f'),joints=a.joints,keys=a.names,labels=l)
        del a
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('profile');p.add_argument('output')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--goal',type=float,default=3.7)
    p.add_argument('--clavicle',type=float,default=1.35)
    p.add_argument('--cost',type=float,default=106.)
    p.add_argument('--reach',type=float,default=.94)
    p.add_argument('--passes',type=int,default=5)
    p.add_argument('--save',action='store_true')
    p.add_argument('--lock',type=float,default=0.)
    p.add_argument('--gradient',type=float,default=.5)
    p.add_argument('--damping',type=float,default=1.8)
    p.add_argument('--fade',type=float,default=0.)
    p.add_argument('--soft',type=float,default=21.)
    p.add_argument('--project',type=float,default=0.)
    assess(p.parse_args())
