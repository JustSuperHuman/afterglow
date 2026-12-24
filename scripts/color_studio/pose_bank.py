"""Deterministic extended pose study. Includes samples between the exercise frames."""
from studio import *
from film_check import motions
from motion import helper_rotations,hinges,stress_bends,compound
import argparse
from setlist import programs

def between(a,m):
    # Midpoint in each parent's frame. A polar average of two rotations
    # gives their shortest-arc midpoint except at a half turn.
    out=m[:-1].copy()
    for i,parent in enumerate(a.parents):
        if parent<0:
            local=m[:,i,:3,:3]
            p=position(m[:,i],a.jp[i])
            origin=.5*(p[1:]+p[:-1])
        else:
            local=relative(m,i,parent)
            origin=position(out[:,parent],a.jp[i])
        u,d,v=np.linalg.svd(local[:-1]+local[1:])
        r=u@v
        if np.linalg.det(r).min()<0:
            raise ValueError('Reflected midpoint')
        if parent>=0:r=out[:,parent,:3,:3]@r
        out[:,i,:3,:3]=r
        out[:,i,:3,3]=origin-r@a.jp[i]
    return helper_rotations(a,out,{k:v for k,v in a.profile.items()if k!='Thumb'},copy=False)

def bank(a,movie,extended=True):
    folder=W/'perform'/'battery'/movie
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(a.who+('-long'if extended else '-short')+'.npz')
    if file.exists():
        with np.load(file) as d:
            assert a.joints==list(d['joints'])
            M=d['mat']
            return M,complete_weights(a,M,d['w'],d['keys']),d['labels'].tolist()
    labels,v,w=motions(a,['show120','latest96'])
    mats=[v];coefs=[w]
    def add(m,label,weights=None):
        mats.append(m)
        labels.extend(f'{label}/{i}'for i in range(len(m)))
        coefs.append(np.stack([a.weights(t)for t in m])if weights is None else weights)
        print(a.who,label,len(m),flush=True)
    for slug in [t.slug for t in programs[a.who]]+['switch']:
        with np.load(W/'perform'/movie/a.who/(slug+'.npz')) as c:
            m=c['mat']
            add(m,movie+'/'+slug,c['w'])
            if extended:add(between(a,m),'intermediate/'+slug)
    raw,_=a.load_capture(True)
    add(helper_rotations(a,raw,a.profile),'test/holdout')
    add(helper_rotations(a,hinges(a,np.arange(159)),a.profile),'test/hinge')
    if extended:
        raw,_=a.load_capture(False)
        add(helper_rotations(a,raw,a.profile),'secondary/capture')
        raw=compound(a,260)
        add(helper_rotations(a,raw,a.profile),'secondary/reaches')
        # Independent directions of the bend and lower-limb roll. Keep
        # the angular range modest in the most folded test cases.
        tracks=[]
        for angle in np.arange(9.5,152.,7.):
            factor=1.-.32*step((angle-119.)/32.)
            for s in [-1,1]:
                for roll in [-54.,0.,54.]:
                    for tilt in [-1,1]:
                        tracks.append([angle,15.*s*factor,roll*factor,23.*tilt,18.*s])
        add(helper_rotations(a,stress_bends(a,tracks),a.profile),'secondary/twist')
    m=np.concatenate(mats);w=np.concatenate(coefs)
    np.savez(file,joints=a.joints,keys=a.names,mat=m.astype('f'),w=w.astype('f'),labels=labels)
    return m.astype('f'),w.astype('f'),labels

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('movie')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    for who in ([opt.who]if opt.who else PAIR):
        a=Model(who,'master',weld=False)
        m,w,n=bank(a,opt.movie)
        print(who,len(n),'poses',flush=True)
        del a,m,w
