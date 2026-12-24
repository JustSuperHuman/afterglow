"""Sculpt the shoulder cap and upper arm in bind space, then evaluate
along the moving bone. Preserve UVs and the entire hand and forearm rig.
Local vertex changes are expressed in millimetres and reprojected onto
the artists' original rig plus its existing pose response controls.
"""
from thorax_fit import *
from sleeve import frames
from armhang import lowered
from axillary_touch import project
from scipy.interpolate import PchipInterpolator

def project_group(o,create):
    torch.set_num_threads(4);set_num_threads(5)
    a,folder=start(o.who,o.src,o.dest)
    m,w,labels=bank(a,o.bank)
    # Cover broad reaches, twists, unloaded motions and the whole weight
    # bearing range. Off-axis glides stay independent on the two sides.
    real=np.array([i for i,k in enumerate(labels) if k.startswith(('secondary/capture/','test/holdout/','secondary/reaches/'))])
    cols=[a.names.index(k) for s in SIDES for g in ('Shoulder','Elbow') for k in control_names(a,g,s)]
    uniform=diverse(w[real][:,cols],o.samples)
    rng=np.random.default_rng(93145)
    src=m[np.r_[real[uniform],rng.choice(real,32,replace=False)]]
    parts=[src];values=[np.ones(len(src))]
    slugs=['press','lunge','row','curl','squat','switch'] if a.who==PAIR[0] else [v.stem for v in (W/'perform'/'stage120'/a.who).glob('*.npz')]
    for slug in slugs:
        f=W/'perform'/'stage120'/a.who/(slug+'.npz')
        if not f.exists():continue
        c=np.load(f)['mat']
        parts.append(c[[0,25,37,49,60,86]])
        values.append(np.full(6,o.film))
    track=W/'perform'/o.motion/a.who/('curl.npz' if a.who==PAIR[0] else 'wide.npz')
    if track.exists():
        parts.append(np.load(track)['mat'][::8])
        values.append(np.full(len(parts[-1]),o.film*1.3))
    for cap in getattr(o,'arm_takes',[]):
        for file in (W/'perform'/cap/a.who).glob('*.npz'):
            parts.append(np.load(file)['mat'][::7])
            values.append(np.full(len(parts[-1]),o.film*1.65))
    x=rng.uniform(size=(36,7))
    mm=lowered(a,x*[28,47,59,116,20,26,65]+[-1,-16,-28,7,-10,-12,-29])
    parts.append(helper_rotations(a,mm,a.profile))
    values.append(np.full(len(mm),1.4))
    if getattr(o,'joint_poses',False):
        from motion import hinges,stress_bends
        rings=hinges(a,[0.,6.,15.,24.,31.,37.,42.,49.,54.,60.,66.,71.,78.,83.,89.,95.,102.,109.,116.,120.,125.,129.,134.,139.,143.,148.,151.,154.,157.,158.])
        parts.append(helper_rotations(a,rings,a.profile))
        values.append(np.full(len(rings),2.65))
        trial=stress_bends(a,[[ang,k*9.,s*43.,.4*k*30.,s*17.]for ang in [31.,82.,109.,121.,129.,136.,142.,148.,151.,155.] for s in [-1.,1.]for k in [-1.,1.]])
        parts.append(helper_rotations(a,trial,a.profile))
        values.append(np.full(len(trial),1.88))
    M=a.canonical(np.concatenate(parts).astype('d'),'Spine2')
    wt=coefficients(a,M,6)
    for side,sgn in zip(SIDES,(1.,-1.)):
        core=create(a,o,side,sgn)
        print(a.who,side,len(core.ix),'vertices',len(core.names),'controls',flush=True)
        project(o,a,core,folder,M,wt,np.concatenate(values))
        del core

class Brachium:
    def __init__(self,a,o,side,sgn):
        self.a,self.o,self.side,self.sgn=a,o,side,sgn
        self.part=side+'Brachium'
        self.names=sum([control_names(a,g,side)for g in ('Shoulder','Elbow')],[])
        self.cols=[a.names.index(k)for k in self.names]
        A,B=[a.head(side+k)*1000. for k in ['Arm','ForeArm']]
        fem=self.fem=a.who==PAIR[1]
        f=self.scale=300/np.linalg.norm(B-A)
        x,y,z=((1000.*a.p-A)*[sgn,1.,1.]*f).T
        live=(a.first>=a.offsets[1])&(a.first<a.offsets[4])& (x>-99.) & (x<324.) & (y>-210.) & (y<116.)
        ids=self.ix=np.flatnonzero(live)
        lut=np.full(len(live),-1)
        lut[ids]=np.arange(len(ids))
        self.f=lut[a.f[live[a.f].all(1)]]
        self.p=a.p[ids].astype(float)*1000.
        self.skin=Skin(a,ids)
        self.op=Membrane(self.p,self.f)
        x,y,z=x[live],y[live],z[live]
        # Surface clock around an anatomically offset centreline. Positive Y
        # points away from the thorax when the arms lower, +Z is anterior.
        def center(v):
            return PchipInterpolator([5.,63.,104.,150.,190.,226.,259.,308.],v)(np.clip(x,5.,308.))
        yc=center([-18,-10,-9,-13,-15,-16,-15,-12] if fem else [-24,-24,-17,-19,-20,-21,-23,-23])
        zc=center([-7,-15,-19,-22,-27,-31,-31,-25] if fem else [21,21,17,7,6,9,13,14])
        Y=(y-yc);Z=(z-zc)*(.92 if fem else .80)
        n=np.sqrt(Y**2+Z**2).clip(12.)
        v=Y/n;u=Z/n
        def angle(deg,width):
            theta=np.deg2rad(deg)
            return np.exp((np.cos(theta)*v+np.sin(theta)*u-1.)/np.deg2rad(width)**2)
        def lump(x0,length,deg,width):
            return bell(x,x0,length)*angle(deg,width)
        taper=band(x,-64.,23.,237.,289.)*band(y,-161.,-103.,77.,103.)
        ring=band(x,16.,97.,236.,281.)*band(y,-139.,-84.,73.,97.)
        lateral=step((v+.52)/.76)
        arm=step((x-29.)/69.)
        # Broad convex cap splitting into the clavicular, lateral and
        # posterior bellies. Insert as a shallow V, never as a circular band.
        boundary=139.-64.*u**2-7.*u
        edge=bell(x,boundary,13.+6.*(1-u**2))*lateral
        cap=(8.9*lump(62,39,9,46)+5.1*lump(42,38,58,25)
            +6.2*lump(55,33,-56,28)-o.groove*3.3*edge
            -1.75*lump(54,41,39,11)-1.65*lump(48,43,-32,12))
        cap*=taper*step((v+.39)/.55)
        # Triceps lateral head, long head and a subtle aponeurotic plane.
        back=(7.4*lump(185,36,-24,32)+3.9*lump(163,53,-68,26)
            -3.0*lump(216,26,-66,16)+1.6*lump(183,49,-103,21))
        # The biceps shortens and its widest part shifts proximally with
        # elbow flexion. Keep relief between the lateral heads.
        flexor=(4.65*lump(187,39,72,30)+3.05*lump(177,41,108,33)
              +3.4*lump(228,26,18,20)-2.35*lump(163,57,39,12)
              -2.65*lump(240,29,81,26))
        muscle=ring*(o.triceps*back+o.biceps*flexor)
        # Keep interior tissue seated. Smooth muscle separation around
        # the entire arm, avoiding a ridge at a mask boundary.
        self.male=1. if not fem else o.female
        self.radial=norm(np.column_stack((np.zeros_like(v),v,u*1.06)))
        self.lift=(o.cap*cap+muscle)*self.male
        self.contract=(ring*(8.1*lump(146,31,81,29)+3.95*lump(151,43,45,23)
                      -4.35*lump(214,39,89,27)-2.7*lump(170,41,-83,23)))*self.male*o.flex
        self.pull=ring*lump(175.,49,82,31)*self.male*o.flex
        self.straight=ring*bell(x,201.,49.)*(.68+.32*v)*self.male
        self.lower=cap*self.male
        self.hollow=ring*step((203.-x)/83.)*angle(141.,32.)*self.male
        self.support=self.weight=np.maximum(taper*(.35+.65*lateral),ring)
        self.artifact=band(x,10.,34.,208.,275.)*step((v+.38)/.81)*self.weight
        self.fairness=self.weight*(.145+.39*lateral+.21*ring)
        self.x=x
        self.collar=taper*angle(60,22)*bell(x,24.,34.)
        self.cleft=band(x,-68.,-27.,51.,114.)*band(y,-135.,-86.,14.,48.)*step((z-25.)/45.)*bell(x+.78*y,-66.,13.)
        self.cleft*=self.male
        self.weight=np.maximum(self.weight,self.cleft)
        self.v=v
        self.u=u
        self.y=y;self.z=z
    def sculpt(self,act,low):
        o=self.o
        ramp=self.lift+self.contract*act+(o.drape-1.)*low*self.lower
        shift=ramp[...,None]*self.radial
        shift[...,0]-=self.sgn*act*self.pull*3.5
        shift[...,1]+=low*(self.straight*o.line-self.hollow*o.inside)
        shift[...,2]-=self.cleft*o.cleft
        return shift
    def fair(self,q):
        o=self.o
        v=self.op.smooth(q,o.fine)
        b=self.op.smooth(q,o.size)
        return ((v-q)*o.fair*self.fairness[:,None]
                +(b-v)*o.broad*self.artifact[:,None])
    def smooth(self,q):
        return self.sculpt(0.,0.)+self.fair(q)
    def apply(self,M,q,ref):
        s,a=self.side,self.a
        out=frames(a,s,M)
        axis=out['D']
        fore=norm(out['H']-out['E'])
        e=(fore*axis).sum(1)[:,None]
        low=step((-axis[:,1:2]-.19)/.75)
        act=step((.969-e)/1.66)
        u=self.sculpt(act,low)
        # Fairing takes place in posed space, before transferring back to
        # the fixed pose basis. Avoid shrinking a compressed inside fold.
        R=to_np(maps(a,M,self.ix))
        return (R@u[...,None])[...,0]+self.fair(q)
def parser():
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('src');p.add_argument('dest')
    p.add_argument('--motion',default='sidePath2')
    p.add_argument('--samples',type=int,default=110);p.add_argument('--bank',default='pathTrialJ')
    for k,v in [('film',2.65),('ridge',.0018),('fine',5.75),('size',13.),('fair',1.05),('broad',.46),
        ('limit',19.5),('female',.71),('cap',1.),('inside',5.),('biceps',1.),('triceps',1.),('groove',1.),
        ('cleft',3.7),('flex',1.),('line',5.),('drape',1.12),('geometry',.66)]:
        p.add_argument('--'+k,type=float,default=v)
    return p
if __name__=='__main__':
    with threadpool_limits(limits=1,user_api='blas'):project_group(parser().parse_args(),Brachium)
