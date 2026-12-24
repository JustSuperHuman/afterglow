"""Sample the visible axillary walls in the space of both the rib cage and the bind mesh."""
from thorax_view import *
from clay import raster
from sleeve import frames
from threadpoolctl import threadpool_limits

def pose(a,who,keys):
    t=inputs(a,keys,clips='staged34')
    m=a.canonical(t,'Spine2')
    return m,coefficients(a,m,2)
def load(a,side,m,w):
    sign=1 if side=='Left'else -1
    P=(a.p-[0,a.hh,0])*[sign*1000.,1000.,1000.]
    x,y,z=P.T
    use=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(x>0)&(x<530.)&(y>-480.)
    ix=np.flatnonzero(use)
    lut=np.full(len(P),-1);lut[ix]=np.arange(len(ix))
    f=lut[a.f[use[a.f].all(1)]]
    if sign<0:f=f[:,::-1]
    U=Skin(a,ix)
    v=to_np(U.evaluate(m,w,False)[0])
    v=(v-[0,a.hh,0])*[sign*1000.,1000.,1000.]
    return ix,P[ix],f,v

def mapping(a,side,keys,o):
    m,w=pose(a,a.who,keys)
    ix,p,f,v=load(a,side,m,w)
    fields=frames(a,side,m)
    print(a.who,side,'in mm',np.round(a.head(side+'Arm')*1000.,2),np.round(a.head('Spine2')*1.e3,1),flush=True)
    for j,key in enumerate(keys):
        q=v[j]
        print(key,'A E D',fields['A'][j].round(2),fields['E'][j].round(2),fields['D'][j].round(3),flush=True)
        b=np.array([[-0.,0,1],[0,-1,0],[-1,0,0]])
        if o.rear:b=np.diag([1.,-1.,-1.])
        shift=q@b
        shift+=np.array([0. if o.rear else 228.,230.,0.])
        z,g=raster(shift.astype('f'),f.astype('i'),p.astype('f'),np.zeros(len(f),'f'),531,456)
        ix=np.arange(90,361,30) if o.rear else np.arange(-120,161,30)
        print('vertical, surface depth at Z =',ix)
        for y in range(120,-220,-o.step):
            col=ix if o.rear else 228-ix
            s=z[230-y,col];e=g[230-y,col,:3]
            print('%4d'%y,' '.join('%3d'%round(d)if d>-900. else '   'for d in s),end='  ')
            if o.grid:
                print(' '.join(('%d,%d,%d'%tuple(np.rint(t))) if d>-900. else ' --'for d,t in zip(s,e)))
            else:print()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR)
    p.add_argument('tag')
    p.add_argument('keys',nargs='+')
    p.add_argument('--side',default='Left')
    p.add_argument('--rear',action='store_true')
    p.add_argument('--grid',action='store_true')
    p.add_argument('--step',type=int,default=30)
    o=p.parse_args()
    with threadpool_limits(limits=1,user_api='blas'):
        torch.set_num_threads(2)
        mapping(ready(o.who,o.tag),o.side,o.keys,o)
