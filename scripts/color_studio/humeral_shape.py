"""Contour refinements for the outer deltoid, brachialis, and triceps.
Rotate a relief map with the deformed *skin*. The inside of the upper arm,
the latissimus contact strip, joint centres and elbow tendon are protected.
"""
from axilla_lift import *
from arm_panel import sectors
from elastic import normal

def relief(a,p,side,o):
    x,y,z,Y,Z=sectors(a,side,p)
    span=np.sqrt(Y*Y+Z*Z).clip(1.)
    u=Z/span;v=Y/span
    def arc(deg,sigma):
        # angles measured from lateral toward anterior
        theta=np.radians(deg)
        return np.exp((v*np.cos(theta)+u*np.sin(theta)-1.)/np.radians(sigma)**2)
    male=1. if a.who==PAIR[0] else .64
    sleeve=band(x,-18.,20.,216.,251.)
    outer=step((v+.37)/.47)
    safe=sleeve*outer*step((y+91.)/37.)
    # Anterior and middle deltoid. The insertion lies farther distally
    # than the lower edge of the anterior head. No circumferential notch.
    crest=(4.25*bell(x,47.+.14*x,33.)*arc(61.-.31*(x-55.),24.)
           +2.62*bell(x,52.,43.)*arc(3.,32.)
           +1.63*bell(x,71.,40.)*arc(-45.,24.))
    div=bell(x,122.-49.*u*u-15.*u,17.+6.*(1.-u*u))
    seam=div*(3.54*arc(53.,32.)+1.28*arc(-41.,24.))
    ridge=(1.05*bell(x,113.,46.)*arc(6.,16.)
            -1.49*bell(x,65.,34.)*arc(26.-.14*(x-75.),12.))
    cap=crest*o.cap-seam*o.line+ridge*o.arc
    # Preserve the outline of the lateral head. Reduce the pointed distal
    # step and restore the long head toward its posterior attachment.
    triceps=(2.8*bell(x,144.,38.)*arc(-36.,22.)
             +1.6*bell(x,175.,60.)*arc(-69.,23.)
             -1.5*bell(x,151.,35.)*arc(-56.-.18*(x-134.),12.)
             -3.45*bell(x,184.,28.)*arc(-37.,25.))
    # The elbow flexors spread transversely as the long head shortens.
    biceps=(3.45*bell(x,170.,41.)*arc(81.,27.)
            +2.31*bell(x,151.,34.)*arc(58.,22.)
            +1.26*bell(x,209.,23.)*arc(29.,21.))
    cleft=(bell(x,163.,49.)*arc(39.+.19*(x-150.),12.)
           +.58*bell(x,180.,32.)*arc(-2.5-.27*(x-150.),16.))
    belly=biceps*o.bicep-2.13*o.interval*cleft+o.tricep*triceps
    contraction=(bell(x,142.,27.)*(2.4*arc(55.,18.)+1.45*arc(84.,18.))
                -bell(x,201.,30.)*1.8*arc(69.,32.))*o.pull
    # Keep the underside, the antecubital crease and the far shoulder
    # out of this fit regardless of shoulder twist.
    front=1.-step((x-160.)/51.)*step((u-.54)/.23)
    return np.stack([cap,belly,contraction],1)*(safe*front*male)[:,None],safe*front

def group(a,side,o):
    names=['ArmPose'+side+suffix for suffix in ['Down','Up35','Up60','Up80','Fwd45','Fwd90','FwdLow45','FwdLow90']]
    names+=['Bend'+side+'Elbow'+str(ang)for ang in [45,60,80,110,130,150,158]if 'Bend'+side+'Elbow'+str(ang) in a.names]
    cols=[a.names.index(k)for k in names]
    slugs=['curl','release','press','lunge','row','squat']if a.who==PAIR[0]else['wide','release','arnold','lunge','deadlift','squat']
    entry=studio_poses(a,[s+'/'+str(i)for s in slugs for i in (0,22,32,49,63,81,92,114)],clips=o.film)
    raw=live(o.bank,a.who)[0].astype(float)
    w=coefficients(a,raw,1)
    sel=diverse(w[:,cols],o.count)
    m=a.canonical(np.concatenate([entry,raw[sel]]),'Spine2')
    w=coefficients(a,m,3);F=w[:,cols].astype('d')
    weight=np.where(np.arange(len(m))<len(entry),o.film_weight,1.)
    return m,w,F,weight,names

def make(a,side,o,folder):
    M,w,F,weight,names=group(a,side,o)
    P=a.p.astype(float)*1.e3
    design,cover=relief(a,P,side,o)
    allow=(a.first>=a.offsets[1])&(a.first<a.offsets[4])
    where=allow&(cover>1.e-5)
    for _ in range(4):where[np.unique(a.f[where[a.f].any(1)])]=True
    ix=np.flatnonzero(where)
    lut=np.full(len(P),-1);lut[ix]=np.arange(len(ix))
    f=lut[a.f[where[a.f].all(1)]]
    mesh=Membrane(P[ix],f)
    U=Skin(a,ix,normals=False)
    strain=F[:,8:]@np.interp([float(n.split('Elbow')[-1])for n in names[8:]],[45.,80.,110.,130.,158.],[.05,.51,.91,1.,.69])
    # Limit the pose-dependent adjustment near the previously-solved
    # high elbow folds. The biceps is already full there.
    elevation=F[:,:8]@np.array([1.,.63,1.,1.,.44,.59,.37,.20])
    power=np.clip(elevation,0.,1.18)
    amount=np.c_[power,power*(1.-.31*strain),strain]*o.strength
    H=F.T*weight
    project=np.linalg.solve(H@F+np.eye(len(names))*o.ridge,H)
    residual=np.zeros((len(names),3*len(ix)))
    for start_ in range(0,len(M),13):
        sl=slice(start_,start_+13)
        q=to_np(U.evaluate(M[sl],w[sl],False)[0]).astype('d')*1000.
        base=mesh.smooth(q,6.)
        N=norm(mesh.smooth(rings(base,f),7.))
        move=(amount[sl]@design[ix].T)[...,None]*N
        R=to_np(maps(a,M[sl],ix)).astype('d')
        desired=(inverse(R)@move[...,None])[...,0]
        residual+=project[:,sl]@desired.reshape(len(q),-1)
    d=mesh.smooth(residual.reshape(len(names),-1,3),o.fade)
    d*=step(cover[ix]/.19)[None,:,None]
    tilt=normal(a,ix,f,M,w,F,d,weight)*o.shade
    good=(np.abs(d).max((0,2))>.00024)|(np.abs(tilt).max((0,2))>.00016)
    assert np.isfinite(d).all() and np.isfinite(tilt).all() and np.abs(tilt).max()<.74
    dest=folder/(o.dest+'-'+side+'ArmForm.npz')
    assert not dest.exists()
    np.savez_compressed(dest,ix=ix[good],rawIndex=a.first[ix[good]],names=names,p=d[:,good]*.001,n=tilt[:,good])
    report=np.linalg.norm((F@d.reshape(len(F.T),-1)).reshape(len(F),-1,3),axis=2)
    print(side,'active',int(good.sum()),'peak',round(float(report.max()),3),'mm 6 studio peaks',report[:48].reshape(6,-1).max(1).round(2),'normal',round(float(abs(tilt).max()),4),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['who','source','dest']:p.add_argument(k)
    p.add_argument('--film',default='staged34');p.add_argument('--bank',default='set163')
    for k,v in dict(count=98,film_weight=2.7,strength=1.,shade=.9,ridge=.34,fade=4.75,
            cap=1.,line=1.,arc=1.,bicep=1.,interval=1.,tricep=1.,pull=1.).items():
        p.add_argument('--'+k.replace('_','-'),default=v,type=type(v))
    o=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1,user_api='blas'):
        a,folder=start(o.who,o.source,o.dest)
        for s in SIDES:make(a,s,o,folder)
