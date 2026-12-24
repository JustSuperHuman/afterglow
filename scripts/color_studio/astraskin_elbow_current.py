"""Verify figure177 directly, including the new arm trajectories and source mapping."""
from astraskin_elbow_finish import *

def figure(actor,tag='figure177'):
    a=ready(actor,tag)
    source=W/'work'/tag/actor
    a.merged=[hashlib.sha256((source/f'{BASE[actor]}-{side}ArmForm.npz').read_bytes()).hexdigest()for side in SIDES]
    return a
def test(a,clock,p,source,sel):
    assert np.array_equal(a.first[p.ids],p.raw)
    assert np.max(abs(a.p[p.ids]*1000.-p.b))<.0002
    assert np.array_equal(np.asarray(a.merged),p.source)
    m=clock.matrices(sel)
    w=complete_weights(a,m,clock.coefs(sel),clock.spec['shapes'])
    surf=Surface(p.b,p.f)
    t=tables(p)
    base=Skin(a,p.ids,device='cpu')
    q,n=map(to_np,base.evaluate(m,w))
    info=region(a,'Elbow',p.side)
    _,_,theta=project(a,info,m)
    edit=from_patch(p,source)
    if edit is not None:
        apply_patch(a,edit.source)
        v,b=map(to_np,Skin(a,p.ids,device='cpu').evaluate(m,w))
    else:v=q;b=n
    aa=metrics(q*1000.,n,*t)
    bb=metrics(v*1000.,b,*t)
    hit0=surf.count(q);hit1=surf.count(v)
    actor=p.name
    print(actor,'controls',len(a.names),'raw index match',len(p.ids),'active',edit is not None,flush=True)
    use=(sel>=47889)&(sel<=47894)
    for j in np.flatnonzero(use|(hit1>0)|(bb[:,0]<0.)):
        print(int(sel[j]),round(float(theta[j]),3),int(hit0[j]),int(hit1[j]),int(aa[j,1]),int(bb[j,1]),
              round(float(aa[j,0]),4),round(float(bb[j,0]),4),flush=True)
    records=dict(samples=sel,theta=theta,before=hit0,after=hit1,initial=aa,final=bb,
                 motionMm=length(v-q).max(1)*1000.,source=p.source)
    np.savez(OUT/f'{actor}-{source}-figure177-set181-rows.npz',**records)
    print('sum',len(sel),int(hit0.sum()),int(hit1.sum()),'min',round(float(bb[:,0].min()),4),flush=True)
if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--bank',default='set181')
    parser.add_argument('--cache',action='store_true')
    parser.add_argument('--stack',default='figure177')
    options=parser.parse_args()
    for actor in options.who:
        a=figure(actor,options.stack)
        src=Reader(a,options.bank)
        if options.cache:lib=library(a,options.bank)
        for side in options.sides:
            if options.cache:build(a,lib,side,options.bank)
            p=read(actor,side,options.bank if options.cache else 'set163')
            rows=np.unique(np.r_[p.risk,np.arange(47870,47912)])
            test(a,src,p,options.label,rows)
            del p
            gc.collect()
        del a,src
        gc.collect()
