"""Calibrate a small smooth leg envelope on deformed triangle surfaces."""
from stance import *
import torch, argparse
SCALE=2.25
def fit(who,o):
    D=np.load(W/'metrics'/f'{who}-{o.source}-stance.npz')
    points=D['p']
    axis=D['r']
    hits=D['hit']
    truth=D['gap']
    G=np.array(guides(who),np.float64)
    I,J=cross_id(G)
    target=torch.tensor(truth.min(1).clip(-62.,22.),dtype=torch.float32)
    crossing=torch.tensor(np.any(hits>0,axis=1))
    valid=torch.tensor(D['rows']>=0)
    def t(x):return torch.tensor(x,dtype=torch.float32)
    ctr=t(points)
    rot=t(axis)
    segment=G[:,0].astype(int)
    s=t([[1.,-1.,1.],[-1.,-1.,1.]])
    origin=t(G)[:,1:]
    weights=t([10.,7.,9.,4.])
    lane=torch.as_tensor(segment,dtype=torch.long)
    center=ctr[:,:,lane]
    frame=rot[:,:,lane]
    def field(vals):
        xyz=vals[:,[1,0,2]]*s[:,None]
        pos=center+torch.matmul(frame,xyz[...,None])[...,0]
        return (pos[:,0,I]-pos[:,1,J]).norm(dim=-1)-vals[I,3]-vals[J,3]
    def train(save=False):
        delta=torch.nn.Parameter(torch.zeros_like(origin))
        def options():return origin+weights*delta
        def cost(report=False):
            G=field(options())
            gap=-SCALE*torch.logsumexp(G*(-1./SCALE),1)
            rel=gap-target
            unsure=target>9.
            diff=torch.where(unsure,torch.minimum(rel,gap.clip(max=10.)-10.),rel)
            # A negative prediction on a clean pose wastes swivel. A
            # positive prediction at an actual hit misses contact.
            overflow=torch.where(crossing,(gap+1.05).relu(),(1.05-gap).relu())
            rho=lambda z: ((1.+(z/5.)**2).sqrt()-1.)*50.
            validrow=(~valid)|save
            reg=delta.square().mean()*.88
            if len(points)<900:reg=reg*1.9
            energy=(rho(diff)*torch.where(crossing,1.,.58)+3.*rho(overflow))*validrow
            if report:
                for label,mask in [('source',valid),('nearby',~valid)]:
                    if not mask.any():continue
                    g=gap.detach().numpy()
                    c=crossing.numpy();z=mask.numpy()
                    print(label,'of',int(sum(z)),'cases',int(sum(c&z)),'med/90% errors',np.percentile(abs(rel.detach().numpy()[z]),[50,90]).round(2),
                          'fp/fn',[(int(sum(z&(g<a)&~c)),int(sum(z&(g>=a)&c)))for a in(0,3,6)],
                          'p98 gap at hits',round(float(np.percentile(g[z&c],98)),2),flush=True)
            return energy.sum()/validrow.sum().clamp_min(1)+reg
        optimizer=torch.optim.LBFGS([delta],lr=.6,max_iter=o.iters,line_search_fn='strong_wolfe',history_size=13,tolerance_change=1.e-7)
        def closure():
            optimizer.zero_grad()
            value=cost()
            value.backward()
            return value
        with torch.no_grad():print('before',float(cost(True)))
        optimizer.step(closure)
        with torch.no_grad():print('after',float(cost(True)))
        return np.c_[G[:,0],options().detach().numpy()]
    if not o.full and len(points)>800:train()
    fitted=train(True)
    print(who,'shift',np.round(np.abs(G-fitted).max(0),3),flush=True)
    output=W/'work'/o.dest
    output.mkdir(exist_ok=True)
    (output/f'{who}-stance.json').write_text(json.dumps(dict(radius=fitted.round(5).tolist(),smooth=SCALE),indent=2))
if __name__=='__main__':
    c=argparse.ArgumentParser()
    c.add_argument('source');c.add_argument('dest')
    c.add_argument('--iters',type=int,default=79)
    c.add_argument('--who',nargs='+',choices=PAIR,default=PAIR)
    c.add_argument('--full',action='store_true')
    o=c.parse_args()
    torch.set_num_threads(4)
    for who in o.who:fit(who,o)

