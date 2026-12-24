"""Align the humeral hinge with a tracked wrist while keeping the palm fixed."""
from armhang import *
from line_of_pull import arc,chain,attach,rotate,mv,signed_arc,segment,update,cyclic_filter
from clearance import region,scan,tests

def report(a,m,s):
    A,B,C=[segment(a,m,s+k) for k in ('Arm','ForeArm','Hand')]
    U=norm(B-A);V=norm(C-B)
    F=m[:,a.idx[s+'Arm'],:3,2]
    d=1 if s=='Left' else -1
    opening=d*signed_arc(F,V,U)
    v=a.analyze(m,s)
    return np.column_stack([np.degrees(opening),*[v[k]for k in ('elbow','upper-twist','fore-twist','hand-twist','hand-swing')]])
def constrain(a,M,blend,o,offset=0.):
    m=M.copy()
    for s,d in zip(SIDES,[1,-1]):
        A,B,C=[segment(a,m,s+k) for k in ('Arm','ForeArm','Hand')]
        if o.pole:
            # Small elbow sweep on the exact wrist-centred IK circle.
            axis=norm(C-A)
            E=mv(rotate(axis,np.full(len(m),d*np.radians(o.pole))),B-A)+A
            update(a,m,s+'Arm',arc(norm(B-A),norm(E-A)),A)
            update(a,m,s+'ForeArm',arc(norm(C-B),norm(C-E)),E)
            B=E
        U=norm(B-A);V=norm(C-B)
        F=m[:,a.idx[s+'Arm'],:3,2]
        opening=signed_arc(F,V,U)
        turn=opening*blend+d*np.radians(offset)
        update(a,m,s+'Arm',rotate(U,turn),A)
        if o.roll or o.share:
            twist=np.radians(a.analyze(m,s)['hand-twist'])
            update(a,m,s+'ForeArm',rotate(V,twist*o.share+d*np.radians(o.roll)),B)
    m=helper_rotations(a,m,{k:v for k,v in a.profile.items()if k not in ('Thumb','Clearance')})
    return m
def measure(a,m,w,label,s,o):
    ids,tri=region(a,'Elbow',1 if s=='Left' else -1)
    G=report(a,m,s)
    q=tests(a,None,m,w,ids)
    r,v=scan(q,Surface(a.p[ids],tri),np.arange(len(m)))
    print(label,s,'inputs [hinge,bend,upper,lower,wrist,tilt]',np.rint(np.percentile(G,[0,50,100],axis=0)).astype(int).tolist(),'hits',len(np.unique(r)),len(r),flush=True)
    if len(r):
        pt=ids[v[:,:2].ravel()]
        print('at',np.rint(np.percentile(a.p[pt]*1e3,[20,80],axis=0)).astype(int).tolist(),'angles',np.rint(np.percentile(G[r],[5,95],axis=0)).astype(int).tolist(),flush=True)
    if o.shoulder:
        h=identify(a,'Shoulder',s,m,w,np.arange(len(m)),depth=False)
        print('shoulder',s,len(h),list(h.items())[:1],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('src')
    p.add_argument('--slugs',nargs='+',default=['lunge','switch'])
    p.add_argument('--blend',nargs='+',type=float,default=[0.,.5,1.])
    p.add_argument('--step',type=int,default=5)
    p.add_argument('--offset',type=float,default=0.)
    p.add_argument('--pole',type=float,default=0.)
    p.add_argument('--roll',type=float,default=0.)
    p.add_argument('--share',type=float,default=0.)
    p.add_argument('--dest')
    p.add_argument('--shoulder',action='store_true')
    o=p.parse_args();torch.set_num_threads(3);set_num_threads(7)
    a=ready(o.who,o.tag)
    for key in o.slugs:
        src=dict(np.load(W/'perform'/o.src/a.who/(key+'.npz')))
        M=src['mat']
        for blend in o.blend:
            m=constrain(a,M,blend,o,o.offset)
            w=coefficients(a,m)
            for s in SIDES:
                measure(a,m[::o.step],w[::o.step],key+' '+str(blend),s,o)
            if o.dest:
                folder=W/'perform'/o.dest/a.who
                folder.mkdir(exist_ok=True,parents=True)
                np.savez(folder/(key+'.npz'),**dict(src,mat=m,w=w,shapes=a.names))

