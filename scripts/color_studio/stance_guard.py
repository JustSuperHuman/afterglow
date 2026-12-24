"""Imported stance adjustment. Extract ankle targets with rigid knee swivel,
then solve the leg triangle with the initial heel height as a soft constraint.
All positions are model-space millimetres. Rotations are rest deltas.
"""
from stance import *
from studio import step

def smoothstep(v):
    t=np.clip(v,0.,1.)
    return t*t*(3.-2.*t)
def cap(v,r):
    x=size(v).clip(1.e-12)
    return v*(r*np.tanh(x/r)/x)[:,None]
def projection(axis,x):return axis*dot(axis,x)[:,None]
def body_data(a,m,G):
    result=[]
    for side,sign in zip(SIDES,(1.,-1.)):
        P,R=joints(a,m,side)
        points=samples(P,R,sign,G)
        h,k,f=P
        low=points[:,15:,1].min(1)
        result.append([P,R,points,low])
    return result

def target_leg(P,rot,ground,angle=.111):
    h,k,f=P
    # A soft lock avoids a singular knee if the old leg was straight.
    leg=f-h
    first=k-h
    fwd=multiply(rot,leg)
    mid=multiply(rot,first)
    a=size(first)
    b=size(f-k)
    d=size(leg)
    u=norm(fwd)
    n=norm(mid-projection(u,mid))
    beta=np.arccos(((d*d+a*a-b*b)/(2*d*a)).clip(-1.,1.))
    reach=fwd.copy()
    reach[:,1]+=(leg[:,1]-fwd[:,1])*smoothstep(beta/.13)*ground
    dist=size(reach)
    rad=np.arccos(((dist*dist+a*a-b*b)/(2*dist*a)).clip(-1.,1.))
    delta=angle*np.tanh((rad-beta)/angle)
    phi=beta+delta
    v=norm(reach)
    turn=shortest(u,v)
    bend=(v*np.cos(phi)[:,None]+multiply(turn,n)*np.sin(phi)[:,None])*a[:,None]
    run=a*np.cos(phi)+np.sqrt(np.maximum(1.,b*b-(a*np.sin(phi))**2))
    tip=v*run[:,None]
    upper=shortest(mid,bend)@rot
    lower=shortest(fwd-mid,tip-bend)@rot
    return upper,lower,bend+h,tip+h

def solve(a,m,G,tau,goal=4.,damping=1.5,soft=6.,passes=9,spin=.51,loaded=.018,free=.156,
          base=.0011,rise=.048,back=.013,drop=1.,trace=False):
    data=body_data(a,m,G)
    I,J=cross_id(G)
    if back<0:
        pick=np.maximum(I,J)<15
        I=I[pick];J=J[pick]
    rs=np.asarray(G)[:,4]
    radius=rs[I]+rs[J]
    below=np.array(G)[:,0]==2
    up=np.array([0.,1.,0.])
    def field(pos):
        diff=pos[0][:,I]-pos[1][:,J]
        d=size(diff).clip(1.e-7)
        gap=d-radius
        g=gap.min(1)
        weights=np.exp((g[:,None]-gap)/tau)
        tot=weights.sum(1)
        return g-tau*np.log(tot),diff*(weights/d/tot[:,None])[:,:,None]
    gap,_=field([x[2] for x in data])
    rows=np.flatnonzero(gap<goal)
    if not len(rows):return [],rows,dict(initial=gap,final=gap)
    st=[]
    eye=np.broadcast_to(np.eye(3),(len(rows),3,3)).copy()
    for i,(P,R,points,low) in enumerate(data):
        h,k,f=P[:,rows]
        raw=points[rows]
        lift=smoothstep((low[rows]-data[1-i][3][rows]-9.)/107.)
        st.append(dict(H=h,F=f,pts=raw,P=P[:,rows],base=raw-h[:,None],pos=raw.copy(),
                       foot=(raw-f[:,None])*below[None,:,None],
                       leg=f-h,unit=norm(f-h),axis=norm(f-h),lift=lift,
                       rot=eye.copy(),twist=np.zeros(len(h)),tilt=np.zeros_like(h),
                       limit=loaded+(free-loaded)*lift,weight=base+rise*lift))
    for iteration in range(int(passes)):
        g,grad=field([s['pos']for s in st])
        strain=np.maximum(goal-g,0.)
        num=strain*strain/(strain+damping)
        den=np.full(len(rows),soft*soft,dtype=float)
        for side,(s,sign,ids) in enumerate(zip(st,(1.,-1.),(I,J))):
            lever=s['pos']-s['H'][:,None]-s['foot']
            tor=np.cross(lever[:,ids],grad*sign).sum(1)
            phi=dot(s['axis'],tor)
            x=tor-s['axis']*phi[:,None]
            # Moving a stance foot vertically costs more than adjusting yaw.
            tangent=np.cross(s['axis'],up)
            x-=tangent*(dot(x,tangent)/(.036+dot(tangent,tangent)))[:,None]
            turn=phi*(1.-np.tanh(s['twist']/spin)**2)
            swing=x*(s['weight']*(1.-np.tanh(size(s['tilt'])/s['limit'])**2))[:,None]
            den+=phi*turn+dot(tor,swing)
            s['turn']=turn;s['swing']=swing
        amount=num/den
        for s in st:
            s['twist']+=.144*np.tanh(amount*s['turn']/.144)
            s['tilt']+=cap(amount[:,None]*s['swing'],.053)
            B=rotvec(cap(s['tilt'],s['limit']))
            s['axis']=multiply(B,s['unit'])
            s['rot']=orient(s['axis'],spin*np.tanh(s['twist']/spin))@B
            s['pos']=s['H'][:,None]+(s['base']-s['foot'])@s['rot'].transpose(0,2,1)+s['foot']
    target=[]
    final=gap.copy()
    final[rows]=field([s['pos']for s in st])[0]
    for s in st:
        h,k,f=s['P']
        upper,lower,mid,end=target_leg(s['P'],s['rot'],drop*(1.-s['lift']))
        target.append((upper,lower,mid,end))
        if trace:
            ground=s['lift']<.05
            shift=size(end-f);bend=size(mid-k)
            print('stance',len(rows),'low',int(sum(ground)),'swivel deg',np.round(np.percentile(abs(np.rad2deg(spin*np.tanh(s['twist']/spin))),[50,90,99,100]),1),'knee',np.percentile(bend,[50,90,99,100]).round(1),
              'ankle',np.percentile(shift,[50,90,99,100]).round(1),'loaded',np.percentile(shift[ground],[50,90,99,100]).round(1),'vertical',np.round(np.max(abs(end[ground,1]-f[ground,1])),2),flush=True)
    return target,rows,dict(initial=gap,final=final)

def apply(a,m,rules,settings,verbose=False):
    G=rules['radius']
    settings=dict(settings)
    field=settings.pop('field',None)
    if field:
        from swivel import swivel,read_net
        m=swivel(a,m,read_net(a,field))
    footing=settings.pop('footing',None)
    if footing:
        from stride_space import fit
        m=fit(a,m,footing)
    carry=settings.pop('carry',None)
    if carry:
        from hip_lead import drive
        m=drive(a,m,**carry)
    heading=settings.pop('heading',0.)
    toes=settings.pop('toes',0.)
    if heading:
        from cross_step import lead
        m=lead(a,m,G,heading,trace=verbose)
    y=m.copy()
    if field and settings.get('passes')==0:
        target=[];rows=np.empty(0,int)
    else:
        target,rows,info=solve(a,m,G,rules['smooth'],**settings,trace=verbose)
    for side,(upper,lower,mid,end) in zip(SIDES,target):
        hi,ki,fi=[a.idx[side+p] for p in ('UpLeg','Leg','Foot')]
        h=position(m[rows,hi],a.jp[hi])
        for j,t,p in [(hi,upper,h),(ki,lower,mid*.001)]:
            y[rows,j,:3,:3]=t@m[rows,j,:3,:3]
            y[rows,j,:3,3]=p-y[rows,j,:3,:3]@a.jp[j]
        foot=np.array(subtree(a,side+'Foot'))
        push=end*.001-position(m[rows,fi],a.jp[fi])
        y[rows[:,None],foot,:3,3]+=push[:,None]
        if verbose:
            print(side,'end err mm',round(float(np.max(size(position(y[rows,ki],a.jp[fi])*1000.-end))),5))
    if verbose and len(rows):
        M=1000.*size(position(m,a.jp)-position(y,a.jp))
        print(a.who,'stance edits',len(rows),'minimum gaps',np.round(np.percentile(info['initial'][rows],[0,25,50,90,100]),1),'->',np.round(np.percentile(info['final'][rows],[0,25,50,90,100]),1))
        print('all rows hand and foot shift max',M[:,[a.idx[i]for i in ['LeftHand','RightHand','LeftFoot','RightFoot']]].max(0).round(3))
    if toes:
        from sole_contact import shoes
        y=shoes(a,y,goal=toes,trace=verbose)
    return y

def rules(a,tag):
    if tag=='prior':return dict(radius=guides(a.who),smooth=2.25)
    return json.loads((W/'work'/tag/(a.who+'-stance.json')).read_text())
