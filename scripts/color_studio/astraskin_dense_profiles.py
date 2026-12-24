"""Shape the interior of a folded nape in a projection local to the deepest reach."""
from astraskin_dense_sections import *

def form(p,low=8.,high=2.,under=6.,over=2.1,tilt=.17,depth=-4.,span=30.,width=83.,fold0=1606.):
    x,y,z=p.b.T
    # Close the two surfaces around the natural crease, without moving
    # the face, ears, or the visible hair cards.
    nape=gaussian(p.b,[-35,1543,-47],[41,27,41])+.715*gaussian(p.b,[38,1546,-44],[33,29,37])
    dome=gaussian(p.b,[-32,1638,-43],[41,24,45])+.75*gaussian(p.b,[34,1636,-40],[35,28,40])
    blend=step((92.-abs(x))/34.)*step((y-1470.)/34.)*step((1678.-y)/38.)*step((10.-z)/31.)
    pinch=step((width-abs(x))/32.)*step((depth+.5*span-z)/span)
    fold=step((fold0-y)/21.)*step((y-1543.)/45.)
    crease=step((y-1598.)/20.)*step((1658.-y)/38.)
    front=low*nape*blend*step((1608.-y)/17.)+under*pinch*fold
    back=high*dome*blend*step((y-1597.)/21.)+over*pinch*crease
    adjustment=np.stack([np.zeros(len(x)),tilt*(back-front),front-back],axis=1)
    inv=np.linalg.inv(p.R[4])
    return np.einsum('vij,vj->vi',inv,adjustment)

def test(tag,opts):
    p=cached(tag)
    gate=fit_gate(p,p)
    surf=Surface(p.b,p.faces)
    for settings in opts:
        d=form(p,*settings)
        alt=shifted(p.q,p.R,p.k@gate,d)
        info=cross_details(p,alt,surf)
        print('params',settings,'peak',round(float(length(d).max()),2),
              'count',sum(z[1]for z in info),'span',max((z[2]for z in info),default=0.))
        if info:
            top=max(info,key=lambda z:z[2])
            e,f=surf.pairs(alt[top[0]])
            pp=p.b[np.c_[e,f]]
            print('worst',top,np.rint(pp.min((0,1))).astype(int),np.rint(pp.max((0,1))).astype(int))
        strains(p,alt,p.n,d)
        if settings==opts[-1]:plot(p,[('#E6B467',p.q),('#ACF7F1',alt)],'sections2')
if __name__=='__main__':
    test('shoot101',[(7.8,1.8,5.,.84,.10,-5.,31.),
                     (7.7,1.9,4.4,.94,.11,-8.,36.),
                     (7.7,1.9,4.7,1.03,.03,-9.,35.),
                     (7.8,1.8,5.,1.,.06,-8.,44.),
                     (7.8,1.8,4.5,1.4,.04,-7.,42.),
                     (7.5,1.9,4.7,1.3,.05,-8.,43.,85.,1607.)])
