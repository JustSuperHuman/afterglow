"""Anatomical thorax sculpt and motion-dependent axillary folds.

Work in a material neighbourhood on the welded mesh. Two screened surface
filters give local fairing and a larger-scale deformation field. Motion and
normals are projected back onto the existing shoulder controls in the bind
frame. No animation-specific controls, topology changes or UV changes.
"""
from elastic import *
import thoracic
from clay import vertex_normals
from batched_response import coefficients
from rig import control_names
from scipy import sparse
import gc

def band(x,a,b,c,d):return step((x-a)/(b-a))*step((d-x)/(d-c))
def bell(x,u,s):return np.exp(-.5*((x-u)/s)**2)
def amount(x):return np.clip(x,0.,1.)
def mx(A,B,t):return A+(B-A)*t[...,None]

class Membrane:
    def __init__(self,p,faces):
        n=len(p)
        self.faces=faces
        tri=p[faces]
        d=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        mass=np.zeros(n)
        E=sparse.csr_matrix((n,n))
        for i in range(3):
            j=(i+1)%3;k=(i+2)%3
            r=tri[:,j]-tri[:,i];v=tri[:,k]-tri[:,i]
            cot=np.einsum('ij,ij->i',r,v)/d.clip(.01)
            E+=sparse.csr_matrix((.5*cot,(faces[:,j],faces[:,k])),shape=(n,n))
            mass+=np.bincount(faces[:,i],d/6.,minlength=n)
        E=(E+E.T).tocsr()
        E.data=np.clip(E.data,.025,6.)
        self.L=(sparse.diags(E.sum(1).A1)-E).tocsc()
        self.m=mass.clip(.2,60.)
        self.filters={}
    def smooth(self,x,length):
        if length not in self.filters:
            self.filters[length]=splu((sparse.diags(self.m)+length**2*self.L).tocsc())
        factor=self.filters[length]
        v=np.moveaxis(x,-2,0).reshape(len(self.m),-1).astype(float)
        for i in range(0,v.shape[1],18):
            v[:,i:i+18]=factor.solve(self.m[:,None]*v[:,i:i+18])
        return np.moveaxis(v.reshape(len(v),*x.shape[:-2],3),0,-2)

class Chest:
    def __init__(self,a,opt):
        self.a=a;self.o=opt
        self.center=np.array([0.,a.hh,0.])*1000.
        P=a.p*1000.-self.center
        x,t,z=P.T
        mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
        mask&=(abs(x)<390.)&(t>-495.)&(t<131.)
        ids=self.ids=np.flatnonzero(mask)
        lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
        f=self.f=lut[a.f[mask[a.f].all(1)]]
        self.p=P[ids]
        x,y,z=self.p.T
        self.x=x;self.z=z;self.t=t=-y;self.u=u=abs(x)
        side=self.side=np.tanh(x/14.)
        self.edge=band(t,-90.,-27.,274.,398.)*step((338.-u)/73.)
        self.neck=1.-step((51.-t)/64.)*step((116.-u)/62.)
        self.zone=self.edge*self.neck
        self.fan=step((225.-u)/49.)*band(t,-15.,45.,183.,238.)*step((z-33.)/77.)
        self.lat=step((u-75.)/67.)*band(t,42.,115.,236.,361.)*step((87.-z)/87.)*step((251.-u)/63.)
        self.delt=band(u,107.,180.,239.,324.)*band(t,-87.,-26.,77.,157.)
        self.axilla=band(u,95.,151.,205.,261.)*band(t,28.,68.,143.,223.)
        self.back=band(u,25.,86.,195.,255.)*step((-z-17.)/64.)*band(t,-35.,19.,176.,318.)
        self.cover=amount(np.maximum.reduce([self.fan,self.lat,self.delt,self.axilla,self.back]))*self.zone
        self.soft=Membrane(self.p,f)
        self.skin=Skin(a,ids)
        self.names=sum([control_names(a,'Shoulder',s)for s in SIDES],[])
        self.cols=[a.names.index(k)for k in self.names]

    def sculpt(self):
        x,u,t,z=self.x,self.u,self.t,self.z
        o=self.o
        side=self.side
        P=self.p
        # Preserve the central sternum, neck and shoulder socket. A broad
        # pectoral fan sweeps up at the humeral attachment. Soften the crease
        # below it and retain the narrow line between the two muscle heads.
        rough=self.soft.smooth(P,o.width)
        sternum=step((u-3.)/22.)
        pec=self.fan
        lat=self.lat
        apron=band(t,75.,124.,177.,221.)
        local=bell(u,123.,35.)*bell(t,136.,47.)
        w=np.maximum.reduce([pec*(.47+.29*local)*(.34+.66*sternum),lat*.72,
            self.back*.43,self.delt*.32,self.axilla*.68])
        U=mx(P,rough,amount(w*o.fair)*self.zone)
        dx,dy,dz=np.zeros_like(x),np.zeros_like(x),np.zeros_like(x)
        outer=step((u-26.)/126.)
        lift=bell(t,161.,48.)*(.64+.36*sternum)
        dy+=pec*(5.4+9.8*outer)*lift*o.lift
        dz+=pec*(4.9*bell(t,72.,35.)*bell(u,69.,74.)-(7.+5.*outer)*bell(t,153.,37.)*(.26+.74*sternum))*o.flat
        dz-=pec*3.1*bell(t,137.,49.)*bell(u,142.,33.)
        dx-=side*pec*apron*(1.1+2.6*outer)*sternum
        # Deltopectoral groove and rounded anterior cap at the upper border.
        line=u-(122.+.90*t)
        zcap=step((z-14.)/59.)*band(t,-24.,18.,76.,119.)*band(u,83.,125.,253.,315.)
        dz+=zcap*o.cap*(-4.2*bell(line,0.,11.)+4.65*bell(line,53.,31.))
        dy+=self.delt*o.cap*2.85*bell(u,223.,44.)*bell(t,-3.,36.)
        # Remove the lump immediately under the arm, carrying the taper
        # progressively down the ribs. Maintain scapular relief.
        dx+=o.taper*side*lat*(-7.25*bell(t,191.,47.)*bell(z,16.,56.)+3.05*bell(t,245.,61.)*bell(z,-53.,69.))
        dz-=o.taper*lat*bell(z,-78.,48.)*bell(t,157.,72.)*3.
        dz+=o.taper*self.back*(3.6*bell(u,135.,36.)*bell(t,93.,54.)-2.6*bell(u,116.,57.)*bell(t,197.,60.))
        plateau=np.stack([dx,dy,dz],1)*self.zone[:,None]
        return U-P+plateau

    def response(self,M,q,R,base):
        # q contains skin positions before the rest-pose revision, in an
        # anatomically registered, moving torso frame.
        p=self.p
        u,t,z=self.u,self.t,self.z
        o=self.o
        new=q+(R@base[...,None])[...,0]
        rest=p+base
        move=new-rest
        smoothed=self.soft.smooth(move,o.motion_width)
        # Fair changes in motion along the surface without transferring
        # movement through the opening at the armpit.
        load=np.maximum.reduce([self.fan*.71,self.axilla*.78,self.delt*.37,self.lat*.69,self.back*.55])
        position=mx(move,smoothed,amount(o.flow*load)*self.zone)
        for side,sgn in zip(SIDES,[1.,-1.]):
            arm,elbow=[self.a.idx[side+k] for k in ('Arm','ForeArm')]
            a=1000.*position3(M[:,arm],self.a.jp[arm])-self.center
            e=1000.*position3(M[:,elbow],self.a.jp[elbow])-self.center
            v=norm(e-a)
            extent=step((sgn*self.x+17.)/34.)
            high=v[:,1:2].clip(0.,1.);down=(-v[:,1:2]).clip(0.,1.)
            front=v[:,2:3].clip(0.,1.);rear=(-v[:,2:3]).clip(0.,1.)
            spread=step((u-2.)/144.)
            # The lower lateral fibres are pulled towards the moving arm.
            # The sternal edge stays seated against the ribcage.
            sweep=band(t,11.,75.,166.,226.)*step((u-1.)/92.)
            latent=step((193.-u)/66.)*step((z-65.)/74.)*self.fan*extent*self.zone
            drift=np.zeros_like(move)
            drift[:,:,0]=sgn*spread*(-10.8*front+4.2*rear-1.7*down+2.4*high)
            drift[:,:,1]=sweep*(o.stretch*(17.*high+5.3*front)-2.8*down+1.5*rear)
            drift[:,:,2]=sweep*(-8.9*high-2.*front-3.25*rear+1.9*down)
            position=mx(position,drift,latent*.87)
            position[:,:,1]+=self.fan*extent*spread*bell(t,136.,56.)*o.stretch*(3.85*high+1.6*front)
            position[:,:,2]-=extent*self.axilla*step((z-21.)/78.)*(high*2.1+front*2.5)
            # Distribute latissimus lengthening over the ribcage, including
            # the attachment behind the arm. Preserve the waist.
            wing=self.lat*extent*self.zone
            position[:,:,0]+=sgn*wing*(high*1.65+front*2.2+rear*1.25)
            position[:,:,1]+=wing*(high*4.15+front*2.35)
        if o.plate:
            position=thoracic.pose(self,position)
            return thoracic.protect(self,M,position,move,R,base)
        return position-move

position3=position

def choose(a,p,opt):
    # Representative real and compound reaches plus the whole range of the
    # authored workout. No per-frame shapes are added to the rig.
    m,w,l=bank(a,opt.bank)
    rows=np.array([i for i,key in enumerate(l) if key.startswith(('secondary/capture/','test/holdout/','secondary/reaches/'))])
    allids=rows[diverse(w[rows][:,p.cols],opt.samples)]
    rng=np.random.default_rng(22095)
    sel=np.r_[allids,rng.choice(rows,54,replace=False)]
    motions=[m[sel]];strength=[np.ones(len(sel))]
    for clip in ['curl','row','squat','lunge','switch','press']:
        C=np.load(W/'perform'/'stage120'/a.who/(clip+'.npz'))['mat']
        block=C[np.unique(np.minimum(len(C)-1,np.array([0,19,26,35,44,60,84,98])))]
        motions.append(block)
        strength.append(np.full(len(block),opt.film))
    M=a.canonical(np.concatenate(motions).astype(float),'Spine2')
    return M,coefficients(a,M,7),np.concatenate(strength)

def inverse(R):
    t=R.swapaxes(-2,-1)
    return np.linalg.solve(t@R+np.eye(3)*.006,t)

def rings(v,f):
    return np.stack([vertex_normals(t,f) for t in v])

def produce(opt):
    torch.set_num_threads(5);set_num_threads(6)
    a,folder=start('mr-color',opt.src,opt.dest)
    p=Chest(a,opt)
    base=p.sculpt()
    if opt.plate:base=thoracic.planar(p,base)
    ids=p.ids
    print('thorax',len(ids),'rest mm',np.percentile(np.linalg.norm(base,axis=-1),[50,95,100]).round(2),flush=True)
    m,w,strength=choose(a,p,opt)
    F=w[:,p.cols].astype(float)
    normal0=a.N[a.first[ids]].astype(float)
    delta_base=vertex_normals(p.p+base,p.f)-vertex_normals(p.p,p.f)
    # Ease out the small legacy shading ripples at the axillary line.
    geom=vertex_normals(p.p+base,p.f)
    target=mx(norm(normal0+delta_base),geom,p.cover*.68)
    baseN=target-normal0
    # Normalize the controls by observed motion before fitting residuals.
    Fw=F.T*strength[None,:]
    B=Fw@F
    optReg=opt.ridge*len(F)
    reg=(np.eye(len(p.cols))*optReg)
    A=np.linalg.solve(B+reg,Fw)
    U=np.zeros((len(A),len(ids)*3))
    print('responses',len(m),'x',F.shape[1],flush=True)
    for i in range(0,len(m),18):
        s=slice(i,i+18)
        q,n=p.skin.evaluate(m[s],w[s])
        q=1000.*to_np(q)-p.center
        R=to_np(maps(a,m[s],ids)).astype(float)
        corr=p.response(m[s],q,R,base)
        inv=inverse(R)
        delta=(inv@corr[...,None])[...,0]
        U+=A[:,s]@delta.reshape(len(q),-1)
    change=U.reshape(len(U),len(ids),3)
    print('key peak mm',np.max(abs(change)),flush=True)
    basisN=np.linalg.solve(B+reg*1.9,Fw)
    dN=np.zeros_like(U)
    # Fit the true surface normal change from the final deformed mesh so
    # highlights follow the moving edge throughout interpolation.
    for i in range(0,len(m),24):
        s=slice(i,i+24)
        q,n=p.skin.evaluate(m[s],w[s])
        q=1000.*to_np(q)-p.center
        R=to_np(maps(a,m[s],ids)).astype(float)
        r=inverse(R)
        alt=q+(R@((F[s]@U).reshape(len(q),-1,3)+base)[...,None])[...,0]
        n0=rings(q,p.f)
        n1=rings(alt,p.f)
        diff=(n1-n0)+(.68*p.cover[:,None])*(n0-to_np(n))
        oldnorm=a.N[a.first[ids]]+(w[s]@p.skin.fields[1].cpu().numpy()).reshape(len(q),-1,3)
        bnorm=norm((r@(to_np(n)+diff)[...,None])[...,0])
        dN+=basisN[:,s]@((bnorm-(norm(oldnorm)+baseN))*np.linalg.norm(oldnorm,axis=2,keepdims=True)).reshape(len(q),-1)
    dN=dN.reshape(change.shape)
    # Avoid numerical residue at boundaries and adjacent materials.
    power=np.maximum.reduce([p.cover,step(np.linalg.norm(base,axis=1)/.002),step(np.max(abs(change),axis=(0,2))/.003)])
    dN*=power[None,:,None]
    baseN*=power[:,None]
    keep=(np.max(abs(change),axis=(0,2))>.00028)|(np.max(abs(dN),axis=(0,2))>.00014)|(np.max(abs(base),axis=1)>.0001)|(np.max(abs(baseN),axis=1)>.0001)
    r=ids[keep]
    data=dict(ix=r,rawIndex=a.first[r],names=p.names,p=(change[:,keep]*.001).astype('f'),n=dN[:,keep].astype('f'),baseP=(base[keep]*.001).astype('f'),baseN=baseN[keep].astype('f'))
    path=folder/(opt.dest+'-Thorax.npz')
    np.savez(path,**data)
    print('revised',len(r),'vertices','max slope',np.max(abs(dN)),flush=True)

if __name__=='__main__':
    par=argparse.ArgumentParser()
    par.add_argument('src');par.add_argument('dest')
    par.add_argument('--bank',default='pathTrialJ')
    par.add_argument('--samples',type=int,default=132)
    par.add_argument('--film',type=float,default=3.5)
    par.add_argument('--ridge',type=float,default=.0007)
    par.add_argument('--flat',type=float,default=1.)
    par.add_argument('--lift',type=float,default=1.)
    par.add_argument('--fair',type=float,default=1.)
    par.add_argument('--width',type=float,default=9.75)
    par.add_argument('--cap',type=float,default=1.)
    par.add_argument('--taper',type=float,default=1.)
    par.add_argument('--flow',type=float,default=1.)
    par.add_argument('--stretch',type=float,default=1.)
    par.add_argument('--motion-width',type=float,default=29.)
    thoracic.options(par)
    with threadpool_limits(limits=1,user_api='blas'):
        produce(par.parse_args())
