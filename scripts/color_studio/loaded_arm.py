"""Elbow contact response. Keep the artist's asymmetric fold until the
upper arm and forearm actually run out of space at high flexion.
"""
from sculpt import *
from relief import cases, motions
from studio import step
from collision import set_num_threads
from scipy import sparse
import shutil

class Loaded(Sculpt):
    def __init__(self,a,patch,sel,opts):
        super().__init__(a,patch,sel,'natural')
        self.goal=self.q0
        self.goalscale=.00121
        self.surfaceScale=.0142*opts.rigidity
        # Closely follow the original extensor, especially in everyday angles.
        inner,sep,axis=self.axes
        z=dot(self.q0-self.origin,inner)
        across=dot(self.q0-self.origin,axis)
        self.local_weight=1.5-1.23*soft((z+17.)/52)*soft((self.bend-32)/60.)
        self.local_weight*=1.-.85*soft((self.bend-120)/34.)
        self.bony=0.0
        self.goalN=self.hold
        # Small angles keep their irregular folds. At full flexion use a
        # curved contact surface between the two muscle bellies.
        d=self.long
        g=bell(z-124,56)*bell(across,53.)
        contact=(-g*4.2+bell(z-47.,20.)*1.28)*soft((self.bend-60.)/63.)
        gate=soft((self.bend-opts.start)/(154.-opts.start))
        gate=gate*gate
        presence=soft((z-1.)/28.)*soft(d.abs()/14.)*self.mask[:,:,0]
        limit=torch.tanh(d.abs()/9.)*(1.86+.62*bell(d,83.))
        pressure=presence*(gate*opts.factor)
        self.hinge=(self.origin,sep,d.sign(),limit,pressure,contact)
        # Feather the contact field into the hand end beyond the forearm.
        self.lap0=self.lap0*.69+self.laplacian(self.q0)*.31
        self.sections=None
        self.sourceN=self.baseN
        self.softest=soft((108.-self.bend)/47.)
        # Twist wrinkles underneath the joint have very short triangles.
        # Keep their oriented area even when viewed from the inside.
        roll=soft((-self.p[None,:,1]+self.a.hh*1.e3-16)/25.)
        self.tip=(bell(d,39.)*roll)[:,self.i]

    def energy(self,q,change):
        total=super().energy(q,change)
        i,j,h=self.i,self.j,self.h
        b=q[:,i]
        n=torch.linalg.cross(q[:,j]-b,q[:,h]-b)
        area=dot(n,self.sourceN)/self.face_area
        self.parts['tip']=((.35-area).relu().square()*self.tip*self.fwt).sum()*.89
        return total+self.parts['tip']

def train(a,p):
    n=len(a.m)
    # Cover real training motions, two independent angular samplings, the
    # workout, and the pronation of a loaded curl. Sample each bank on its own.
    base=p.selection(a,limit=182)
    val,_=a.load_capture(True)
    raw=helper_rotations(a,val,a.profile)
    keys=a.analyze(raw,p.side)
    deg=keys['elbow']
    risk=np.where((deg>130)|((deg>48)&(abs(keys['fore-twist'])>45)))[0]
    labels,film,wt=motions(a,['show120','latest96'])
    ids=np.where(a.analyze(film,p.side)['elbow']>32)[0]
    rng=np.random.default_rng(654)
    if len(risk)>91:risk=rng.choice(risk,91,replace=False)
    angles=np.arange(14,159,4).tolist()+[146,150,154,156,157,158]
    posed=helper_rotations(a,hinges(a,angles),a.profile)
    extra=np.concatenate((raw[risk],film[ids[::14]],posed))
    a.m=np.concatenate([a.m,extra])
    a.coefs=np.concatenate([a.coefs,np.stack([a.weights(t) for t in extra])])
    return np.r_[base,np.arange(n,len(a.m))]

def build(opts):
    set_num_threads(12)
    who='mr-color'
    a=prepare(who,Model(who,opts.base))
    folder=pathof(opts.dest,a)
    folder.mkdir(exist_ok=True,parents=True)
    (folder/'base.txt').write_text(opts.base)
    for key in ['match_comp','match_flex']:
        for side in SIDES:apply_patch(a,pathof(key,a)/(side+'Knee.npz'))
    begin=time.monotonic()
    for side in ([opts.side]if opts.side else SIDES):
        dst=folder/(side+'Elbow.npz')
        if not(opts.resume and dst.is_file()):
            p=Patch(a,'Elbow',side)
            sel=train(a,p)
            s=Loaded(a,p,sel,opts)
            s.save(folder,opts.iters,opts.rounds)
            del s
            torch.cuda.empty_cache()
        apply_patch(a,dst)
        print(who,side,'elapsed',round(time.monotonic()-begin,1),flush=True)
    if opts.export:
        write(a,opts.dest)
        shutil.copy2(W/'match_flex'/'ms-color.glb',W/opts.dest/'ms-color.glb')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('dest')
    p.add_argument('--base',default='match_round')
    p.add_argument('--iters',type=int,default=439)
    p.add_argument('--rounds',type=int,default=8)
    p.add_argument('--factor',type=float,default=.314)
    p.add_argument('--start',type=float,default=116.)
    p.add_argument('--rigidity',type=float,default=1.)
    p.add_argument('--side',choices=SIDES)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--export',action='store_true')
    build(p.parse_args())

