"""Cervical weight transfer and reduction of spurious arm motion on the neck."""
from strain import *
from critical import region_values,measure
from film_check import motions
from rig import control_names
from fit import soft
from studio import quat
import gc,json

class Collar(Patch):
    def __init__(self,a,wide=False):
        self.id='Collar';self.group='Neck';self.side=''
        self.a=a
        self.names=sum([control_names(a,'Shoulder',s) for s in SIDES],[])
        self.cols=[a.names.index(k) for k in self.names]
        P=a.p*1000.
        self.origin=c=a.jp[a.idx['Neck']]*1000.
        x,y,z=(P-c).T
        u=abs(x)
        # Four-influence skin. Front collar stays attached to the chest
        # and jaw, with a smooth transition across the neck socket.
        joints=a.J[a.first];w=a.W[a.first]
        def total(names):
            out=np.zeros(len(x))
            for name in names:out+=np.sum((joints==a.idx[name])*w,1)
            return out
        neck=total(['Neck','CC_Base_NeckTwist02'])
        trunk=total(['Spine2','Spine1'])
        base=trunk+neck
        active=(a.first<a.offsets[4])&(u<147.)&(y>-157.)&(y<106.)&(base>.075)
        mask=step((142.-u)/59.)*step((y+148.)/59.)*step((82.-y)/47.)*step((base-.10)/.56)
        mask*=active
        if wide and a.who=='mr-color':
            # Carry compression into the lower occiput. Fade below the
            # mandible to keep the expression keys and hairline intact.
            rear=step((39.-P[:,2])/50.)*step((82.-u)/29.)*step((1665.-P[:,1])/52.)*step((P[:,1]-1514.)/48.)
            lower=step((71.-u)/31.)*step((1605.-P[:,1])/36.)*step((P[:,1]-1510.)/40.)*step((99.-P[:,2])/19.)
            mask=np.maximum(mask,np.maximum(rear,lower)*(a.first<a.offsets[1]))
        sel=mask>.0001
        for j in range(2):sel[np.unique(a.f[sel[a.f].any(1)])]=True
        self.ix=ids=np.flatnonzero(sel)
        self.n=len(ids)
        lut=np.full(len(x),-1)
        lut[ids]=np.arange(len(ids))
        self.p=P[ids];self.mask=mask[ids]
        self.edges=lut[a.edges[sel[a.edges].all(1)]]
        self.rest=np.linalg.norm(np.diff(self.p[self.edges],axis=1)[:,0],axis=1)
        self.faces=lut[a.f[sel[a.f].all(1)]]
        self.vertices=a.first[ids]
        self.ref=a.N[self.vertices]
        self.x=x[ids];self.y=y[ids];self.z=z[ids];self.u=u[ids]
        self.trunk=trunk[ids];self.neck=neck[ids]

    def clear(self,amount,span):
        a=self.a;ids=self.ix
        # The clavicle rolls under the sternocleidomastoid. Remove the
        # unwanted shoulder weights on the front of the larynx.
        load=step((span-self.u)/62.)*step((self.y+123.)/61.)*step((95.-self.y)/57.)
        load*=step((self.neck+self.trunk-.035)/.43)
        load*=step((self.z+91.)/44.)
        k=np.ix_(self.cols,ids)
        data=dict(ix=ids,rawIndex=a.first[ids],names=self.names)
        for name,label in [('POSITION','p'),('NORMAL','n')]:
            data[label]=(-amount*load[None,:,None]*a.morphs(name)[k]).astype('f')
        return data
def diagnose(a,p,M,X,L,name,opt):
    s=Skin(a,p.ix)
    info=region_values(p)
    le,ar,me,mf=info[5:]
    live=(le>.61)&(me>.014)
    wall=(ar>.31)&(mf>.014)
    counts=torch.zeros((len(M),10),device=DEFAULT_DEVICE)
    record=torch.ones(len(p.faces),device=DEFAULT_DEVICE)
    for n in range(0,len(M),42):
        sl=slice(n,n+42)
        q,N=s.evaluate(M[sl],X[sl])
        raw,b,c,t=measure(1000.*q,N,info)
        e=raw[:,live]
        for j,k in enumerate([e>2.,e<.35,(b<0)&wall,(t<.1)&wall,(c<.707)&wall,((b<.163)&wall)]):
            counts[sl,j]=k.sum(1)
        counts[sl,6]=e.max(1).values;counts[sl,7]=e.min(1).values
        counts[sl,8]=b[:,wall].min(1).values;counts[sl,9]=c[:,wall].min(1).values
        record=torch.minimum(record,b.amin(0))
    c=to_np(counts);lowest=to_np(record)
    print(name,'sites',p.n,'tri',len(p.faces),'reversed',int((lowest[to_np(wall)]<0).sum()),flush=True)
    print('top',L[np.argmin(c[:,8])],p.p[p.faces[np.argmin(np.where(to_np(wall),lowest,10.))]].mean(0).round().astype(int),'min',np.min(c[:,8]),flush=True)
    for s in ['stage120','show120','test/holdout','secondary/capture','secondary/reaches']:
        ix=np.array([label.startswith(s+'/') for label in L])
        if not ix.any():continue
        d=c[ix]
        print(s,'errors',d[:,:6].sum(0).astype(int).tolist(),'range',
            np.round([d[:,6].max(),*d[:,7:].min(0)],3),flush=True)
    np.savez(W/'metrics'/f'{a.who}-{name}-collar.npz',counts=c,labels=L,p=p.p,faces=p.faces,signed=lowest,wall=to_np(wall))

def collect(a,opt):
    labels,frames,keys=motions(a,['stage120'])
    m,w,l=bank(a,opt.cap)
    X=np.concatenate([keys,w])
    M=a.canonical(np.concatenate([frames,m]).astype('d'),'Spine2').astype('f')
    return M,X,labels+list(l),len(frames)

def execute(opt):
    torch.set_num_threads(4);set_num_threads(7)
    if opt.dest:
        a,folder=start(opt.who,opt.src,opt.dest)
    else:a=ready(opt.who,opt.src)
    p=Collar(a,opt.wide)
    M,X,L,cut=collect(a,opt)
    if opt.original or not opt.dest:diagnose(a,p,M,X,L,opt.src,opt)
    if not opt.dest:return
    if opt.amount>0.:
        data=p.clear(opt.amount,opt.span)
        path=folder/(opt.dest+'-Throat.npz')
        np.savez(path,**data)
        apply_patch(a,path)
    if opt.solve:
        from cervical import solve
        solve(a,p,M,X,L,cut,opt,folder)
        X=complete_weights(a,M,X)
    diagnose(a,p,M,X,L,opt.dest,opt)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('src');parser.add_argument('dest',nargs='?')
    parser.add_argument('--who',default='mr-color',choices=PAIR)
    parser.add_argument('--cap',default='pathTrialJ')
    parser.add_argument('--original',action='store_true')
    parser.add_argument('--solve',action='store_true')
    parser.add_argument('--amount',type=float,default=.976)
    parser.add_argument('--span',type=float,default=113.)
    parser.add_argument('--scale',type=float,default=1.)
    parser.add_argument('--iters',type=int,default=167)
    parser.add_argument('--passes',type=int,default=1)
    parser.add_argument('--wide',action='store_true')
    for key,v in [('film',2.),('high',1.79),('low',.386),('length',.55),('area',.28),('align',.53),('under',.182),('limit',13.5),('ridge',.004),('smooth',0.),('shade',1.)]:
        parser.add_argument('--'+key,type=float,default=v)
    for key,v in [('part',85),('anchor',19),('free',34),('polish',0),('rings',5)]:
        parser.add_argument('--'+key,type=int,default=v)
    execute(parser.parse_args())
