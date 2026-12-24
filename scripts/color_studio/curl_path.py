"""Loaded elbow arcs in anatomical coordinates, with the hand and dumbbell
travelling as a single body. No change to finger angles or load dimensions."""
from armhang import *
from performance import subtree,rotate_at,arc
from line_of_pull import segment,mv,update,signed_arc,rotate
from scipy.ndimage import gaussian_filter1d
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
import shutil

def direct(a,src,spread,opt=None):
    fem=a.who==PAIR[1]
    old=src['mat']
    loaded=src['gear'].copy()
    n=len(old)
    m=old.copy()
    i=0
    R=m[:,a.idx['Spine2'],:3,:3]
    P=np.linalg.inv(R)
    v=lambda key,o:getattr(opt,key,o)
    for s,sign in zip(SIDES,(1.,-1.)):
        O,A,B,C=[segment(a,old,s+p) for p in ('Shoulder','Arm','ForeArm','Hand')]
        # Clavicle unloaded at the lower end, rising slightly at contraction.
        before=norm(B-A)
        distal=norm(C-B)
        lift=np.arccos((before*distal).sum(1).clip(-1.,1.))
        phase=(lift-lift.min())/np.ptp(lift)
        tension=step((phase-.45)/.55)
        F=np.radians(v('rest',19. if fem else 14.))*(1.-phase)+phase*np.radians(v('top',134. if fem else 125.))
        length=lambda x:np.linalg.norm(x,axis=1,keepdims=True)
        ct=mv(P,A-O)
        L=length(A-O)
        target=ct*.15
        y0=v('height',-15.)
        z0=v('rear',-37.)
        target[:,1]+=.85*(y0+4.*tension)*.001
        target[:,2]+=.85*(z0+(4. if fem else 5.)*tension)*.001
        target[:,0]=sign*np.sqrt((L[:,0]**2-(target[:,1:]**2).sum(1)).clip(.001))
        root=O+mv(R,target)
        adjust=arc(norm(A-O),norm(root-O))
        update(a,m,s+'Shoulder',adjust,O)
        # Adduction follows the clearance profile. Allow a little forward
        # swing near the top while keeping the elbow close to the ribs.
        deg=np.broadcast_to(spread,(2,n))[i]
        out=np.radians(deg)
        load=v('travel',10. if fem else 9.)
        fall=v('back',-1. if fem else -6.)
        ahead=np.radians(fall+load*tension)
        U=np.column_stack((sign*np.sin(out),-np.cos(out)*np.cos(ahead),np.cos(out)*np.sin(ahead)))
        U=mv(R,U)
        elbow=root+U*length(B-A)
        # Two free weights. The wide curl is externally rotated; for hammer
        # curls the neutral palms turn towards one another as the load rises.
        swing=v('swing',53. if fem else -2.)
        initial=v('wide',53. if fem else 21.)+sign*v('offset',0.)
        yaw=np.radians(swing+(initial-swing)*(1.-phase)**2.3)
        guide=mv(R,np.column_stack((sign*np.sin(yaw),np.zeros(n),np.cos(yaw))))
        V=norm(guide-U*(guide*U).sum(1,keepdims=True))
        axis=norm(U*np.cos(F[:,None])+V*np.sin(F[:,None]))
        hand=elbow+axis*length(C-B)
        Sa=arc(before,U)
        oldaxis=mv(Sa,distal)
        turn=signed_arc(oldaxis,axis,U)
        # Don't drag the biceps around a nearly straight arm.
        sup=turn*(.33+.64*step((F-.21)/1.16))
        Sa=rotate(U,sup)@Sa
        Sb=arc(mv(Sa,distal),axis)@Sa
        if v('align',False):
            # Rest +Z is the biceps direction. Register its plane to each
            # elbow arc with equal rotation on the left and right sides.
            Y=norm(np.cross(V,U))*sign
            RR=np.stack([sign*U,Y,V],axis=-1)
            compensation=v('elbowplane',-7. if fem else 4.)
            lead=v('lead',-8. if fem else -12.)
            yawoff=np.radians(compensation+lead*(1.-phase)**2)
            top=rotate(U,yawoff*sign)@RR
            Sa=top@old[:,a.idx[s+'Arm'],:3,:3].swapaxes(1,2)
            forward=V*np.cos(F[:,None])-U*np.sin(F[:,None])
            bottom=np.stack([sign*axis,Y,forward],axis=-1)
            own=old[:,a.idx[s+'ForeArm'],:3,:3]
            # The hand, its descendants and the load remain one rigid
            # assembly. Set palm orientation using the actual shaft axis.
            pin=mv(own.swapaxes(1,2),src['gear'][:,i,:3,1])
            u=mv(bottom,pin)
            basepin=v('roll',77. if fem else 4.)+v('turn',4. if fem else 5.)*phase
            basepin+=v('wrap',0.)*(1.-phase)**2.3
            basepin+=v('balance',0.)*sign*(1.-phase)**1.65
            turn=np.radians(basepin)
            pos=forward*np.cos(turn[:,None])+Y*np.sin(turn[:,None])
            alpha=signed_arc(u,pos,axis)
            Sb=rotate(axis,alpha)@bottom@own.swapaxes(1,2)
        update(a,m,s+'Arm',Sa,root)
        update(a,m,s+'ForeArm',Sb,elbow)
        ix=subtree(a,s+'Hand')
        rotate_at(m,ix,Sb,C)
        m[:,:,:3,3][:,ix]+=(hand-C)[:,None]
        ref=a.idx[s+'Hand']
        loaded[:,i]=m[:,ref]@np.linalg.inv(old[:,ref])@src['gear'][:,i]
        i+=1
    m=helper_rotations(a,m,{k:v for k,v in a.profile.items() if k not in ['Thumb','Clearance']})
    result=dict(src,mat=m,gear=loaded,w=coefficients(a,m,3),shapes=a.names)
    return result

def report(a,data,rows,prefix='',hits=False):
    m=a.canonical(data['mat'][rows],'Spine2')
    w=data['w'][rows]
    gaps=[]
    for s in SIDES:
        b=frames(a,s,m)
        v=tissue(a,m,w,s)
        gaps.append(v[:,::2].min(1))
        stat=a.analyze(m,s)
        print(prefix,s,'elbow',np.round([stat['elbow'].min(),stat['elbow'].max()],1),'arm roll',np.rint([stat['upper-twist'].min(),stat['upper-twist'].max()]),'lower roll',np.rint([stat['fore-twist'].min(),stat['fore-twist'].max()]),flush=True)
        for j,i in enumerate(rows):
            print(i,'E',np.rint(b['E'][j]).astype(int).tolist(),'H',np.rint(b['H'][j]).astype(int).tolist(),'gap',v[j,::2].round(1).tolist(),flush=True)
        if hits:
            hit=identify(a,'Shoulder',s,data['mat'],data['w'],np.arange(len(data['mat'])),depth=False)
            print(s,len(hit),'contacts',list(hit)[:14],flush=True)
    return np.stack(gaps)
def sample(o):
    torch.set_num_threads(3);set_num_threads(6)
    a=ready(o.who,o.tag)
    cap=o.source or ('formMr7' if o.who==PAIR[0] else 'stage120')
    slug='curl' if o.who==PAIR[0] else 'wide'
    base=W/'perform'/cap/o.who
    data=dict(np.load(base/(slug+'.npz')))
    rows=np.array(o.rows)
    for alpha in o.sweep:
        values=direct(a,data,alpha,o)
        report(a,values,rows,str(alpha),o.hits)
        if o.dest:
            folder=W/'perform'/o.dest/o.who
            folder.mkdir(exist_ok=True,parents=True)
            for path in base.glob('*.glb'):
                if not (folder/path.name).exists():shutil.copy2(path,folder/path.name)
            np.savez(folder/(slug+'.npz'),**values)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag');p.add_argument('who',choices=PAIR)
    p.add_argument('--source');p.add_argument('--dest')
    p.add_argument('--sweep',type=float,nargs='+',default=[10.])
    p.add_argument('--rows',nargs='+',type=int,default=[0,20,32,42,60])
    p.add_argument('--hits',action='store_true')
    p.add_argument('--align',action='store_true')
    for key in ('rest','top','travel','back','swing','wide','height','rear','elbowplane','lead','roll','turn','balance','wrap','offset'):
        p.add_argument('--'+key,type=float,default=argparse.SUPPRESS)
    sample(p.parse_args())
