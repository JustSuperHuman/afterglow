"""Search for a relaxed pose with stable upper arm and hand contact.
Evaluate each candidate in the same torso, with the same body surface.
"""
from arm_landing import *
from types import SimpleNamespace
from itertools import product
def check(o):
    a=ready(o.who,o.tag)
    base=W/'perform'/('formMr7' if o.who==PAIR[0] else 'stage120')/o.who
    slug='curl' if o.who==PAIR[0] else 'wide'
    src=np.load(base/(slug+'.npz'))['mat'][:1]
    torch.set_num_threads(3);set_num_threads(6)
    probes=[Gap(a,s)for s in SIDES]
    leg=[Lower(a,s)for s in SIDES]
    variants=np.array(list(product(o.level,o.across,o.pitch,o.twist)),float)
    n=len(variants)
    frame=np.repeat(src,n,axis=0)
    o.level,o.across,o.pitch,o.twist=variants.T
    rest=np.zeros((2,n))
    upper=rest+(2.5 if o.who==PAIR[1] else 8.15)
    bottom=rest+(9.9 if o.who==PAIR[1] else 5.7)
    # Downsample only in the broad phase.
    mi=[np.arange(0,len(p.arm),6)for p in probes]
    li=[np.arange(0,len(p.pos),10)for p in leg]
    def test(u,l,detail=False):
        M,Wt=hanging(a,frame,u,l,rest,rest,o)
        data=[]
        for i in [0,1]:
            p=probes[i]
            q=leg[i]
            d=p.read(M,Wt,6)
            e=q.read(M,Wt,10)
            m=p.level[mi[i]]
            ms=mi[i]
            h=q.hand[li[i]]
            F=[d[:,m<=.84].min(1),d[:,m>.84].min(1),e[:,~h].min(1),e[:,h].min(1)]
            for x,y in [(.13,.34),(.34,.58),(.58,.79),(.79,.94)]:
                F.append(d[:,(m>x)&(m<=y)].min(1))
            if detail:F.extend([np.sum(d[:,m<.85]<6.,axis=1),np.sum(e[:,h]<5.,axis=1)])
            data.append(np.stack(F,axis=-1))
        return np.stack(data)
    for k in range(o.iters):
        v=test(upper,bottom)
        # The elbow and upper arm must clear the trunk together.
        gap=np.minimum(v[...,0],np.minimum(v[...,1],v[...,2]))
        adj=np.clip((1.53-gap)/(3.9 if k<2 else 2.65),-2.35,2.5)
        bottom+=np.clip((2.28-v[...,3]-5.*adj)/6.25,-5.,5.)
        upper+=adj
        print('step',k,np.percentile(gap,[0,20,50,90,100]).round(2),flush=True)
    v=test(upper,bottom,True)
    # Seek contact on the length of the upper arm, while keeping a
    # relaxed line from shoulder to wrist and some room over the elbow.
    score=np.maximum(0.,v[...,4:7]-3.).sum(-1)+np.abs(v[...,3]-2.25)*2.4
    score+=np.maximum(0.,1.13-v[...,:4].min(-1))*24.
    score+=np.maximum(0.,.8-v[...,3])*7.5-.15*v[...,-2]
    score+=.62*abs(upper-bottom)+np.maximum(0.,.6-v[...,-1])*.18
    cost=score.mean(0)+.33*score.max(0)
    for side,i in [('pair',None),('Left',0),('Right',1)]:
        for j in np.argsort(cost if i is None else score[i])[:o.show]:
            print(side,'test',int(j),variants[j].astype(int).tolist(),'angles',np.r_[upper[:,j],bottom[:,j]].round(1),'score',score[:,j].round(1))
            for r in ([0,1] if i is None else [i]):print(SIDES[r],v[r,j].round(1))
    np.savez(W/'metrics'/('abduction-'+o.who+'-'+o.out+'.npz'),cost=cost,score=score,v=v,us=upper,fs=bottom,config=variants)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who');p.add_argument('tag');p.add_argument('out')
    for k,v in [('level',[-28.,-19.]),('across',[-43.,-28.,-13.,0.]),('pitch',[-6.,0.,5.,10.,15.]),('twist',[-23.,-5.,11.,26.])]:
        p.add_argument('--'+k,type=float,nargs='+',default=v)
    p.add_argument('--iters',type=int,default=6);p.add_argument('--show',type=int,default=5)
    for k,v in [('sway',-1.),('sweep',39.),('swing',8.),('bend',11.85),('roll',-8.),('deviation',-3.),('wrist',.2)]:
        p.add_argument('--'+k,type=float,default=v)
    check(p.parse_args())

