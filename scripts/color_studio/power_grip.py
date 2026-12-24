"""A fitted power grip. The thumb rests on the index curl outside the shaft."""
from studio import *
from grasp import sets,inputs,joint_ids,articulate
from handle_fit import hand_model,local
from clay import raster,vertex_normals
from collision import Surface
from scipy.ndimage import distance_transform_edt,gaussian_filter
import torch,torch.nn.functional as nnf
import argparse,time

def index_surface(q,cat,faces,sign):
    # Look through the fingers toward the palm. The front of the folded
    # fingers is the supporting surface for the pad of the thumb.
    width=256
    zoom=1.4
    p=(q[:,[0,2,1]]*np.array([sign*zoom,zoom,-1.])+np.array([0.,width/2,0.])).astype('f')
    use=(cat<4)&(q[:,1]<-19.)
    tri=faces[use[faces].all(1)]
    height,_=raster(p,tri.astype('i'),np.zeros_like(p),np.zeros(len(tri),'f'),width,width)
    distance,closest=distance_transform_edt(height<0,return_indices=True)
    field=height[tuple(closest)]-distance*1.45/zoom
    field=gaussian_filter(field,.99)
    return tensor(field[None,None]),zoom

def solve(a,side,bar,config,opt):
    sign=1 if side=='Left' else -1
    key=int(bar)*2+SIDES.index(side)
    cap=np.load(W/'perform'/opt.cap/a.who/('row.npz'if bar else 'curl.npz'))
    m,g=local(a,cap['mat'][30:31],cap['gear'][30:31,0 if bar else key],side)
    ids,cat=sets(a,side)
    raw=a.first[ids]
    lut=np.full(len(a.p),-1);lut[ids]=np.arange(len(ids))
    tri=lut[a.f]
    tri=tri[(tri>=0).all(1)]
    surf=Surface(a.p[ids],tri[(raw[tri]<a.offsets[4]).all(1)])
    forward,model,pivot=hand_model(a,side,ids,m)
    axis=tensor(g[0,:3,1]);origin=tensor(g[0,:3,3]*1000)-pivot
    center=origin-axis*(axis*origin).sum()
    radius=config['radius'][key]*1e3
    current=tensor(inputs(a,m,side)[0])
    before=forward(current)
    frozen=to_np(before)
    assert float((before-(model.evaluate(m,a.weights(m[0])[None],False)[0][0]*1000-pivot)).abs().max())<.2
    field,scale=index_surface(frozen,cat,tri,sign)
    bones=a.J[raw][np.arange(len(ids)),a.W[raw].argmax(1)]
    tip=np.where(bones==a.idx[side+'HandThumb3'])[0]
    mid=np.where(bones==a.idx[side+'HandThumb2'])[0]
    thumb=np.where(cat==4)[0]
    allpads=np.r_[tip,mid]
    field_width=field.shape[-1]
    target=17.5 if a.who==PAIR[0] else 15.
    old_pad=before[tip].mean(0)
    goal=old_pad+tensor([2.*sign,-target,2.])
    control=torch.zeros((3,3),device=DEFAULT_DEVICE,requires_grad=True)
    limit=tensor([[.066,.066,.073],[.057,.061,.068],[.043,.054,.038]])
    def state():
        v=torch.cat((current[:4],current[4:]+control[None]*limit[None]))
        return v,forward(v)
    def error(q):
        h=q[allpads]
        uv=h[:,[0,2]]*tensor([scale*sign,scale])+tensor([0.,field_width/2])
        uv=2.*uv/(field_width-1)-1.
        floor=nnf.grid_sample(field,uv[None,None,:,:],mode='bilinear',align_corners=True,padding_mode='border').ravel()
        space=-h[:,1]-floor
        local=q[thumb]-center
        handle=(local-(local*axis).sum(1,keepdims=True)*axis).norm(dim=-1)-radius
        return space,handle
    def report(q,title):
        gap,handle=error(q)
        e,f=surf.pairs(to_np(q))
        bad=cat[e[:,0]]+cat[f[:,0]]
        t=np.sum((cat[e[:,0]]==4)|(cat[f[:,0]]==4))
        print(a.who,side,'bar'if bar else 'db',title,len(e),'thumb',t,'finger/shaft',round(float(gap.min()),2),round(float(handle.min()),2),
            'tip',to_np(q[tip].mean(0)).round(2),flush=True)
    report(before,'begin')
    def optimize(count,detail):
        optimizer=torch.optim.LBFGS([control],max_iter=count,history_size=15,lr=.73,line_search_fn='strong_wolfe',tolerance_change=1.e-8)
        def closure():
            optimizer.zero_grad(set_to_none=True)
            v,q=state()
            gap,handle=error(q)
            base=(q[tip].mean(0)-goal).square().sum()
            prior=control.square().sum()+1.35*control[-1].square().sum()
            proximal=(q[mid]-before[mid]).square().sum(-1).mean()
            if detail:
                pads=torch.topk(gap[:len(tip)],15,largest=False).values
                loss=.012*base+.62*prior+.011*proximal
                loss+=.98*(opt.margin-gap).relu().square().sum()+3.01*(pads.mean()-(opt.margin+.05)).square()
                loss+=1.12*(.18-handle).relu().square().sum()
                loss+=8.*(control.abs()-1.62).relu().square().sum()
            else:
                loss=.51*base+.91*prior+.025*proximal+.081*(.45-handle).relu().square().sum()
            loss.backward()
            return loss
        optimizer.step(closure)
    optimize(32,False)
    optimize(100,True)
    with torch.no_grad():
        result,q=state()
        report(q,'new')
        config['values'][key]=to_np(result)

def run(opt):
    for who in ([opt.who] if opt.who else PAIR):
        a=Model(who,opt.tag)
        folder=W/'work'/opt.output/who
        folder.mkdir(exist_ok=True,parents=True)
        cfg=dict(np.load(W/'work'/'approved'/who/'grips.npz'))
        for bar in (False,True):
            for side in SIDES:solve(a,side,bar,cfg,opt)
        np.savez(folder/'grips.npz',**cfg)
        del a

if __name__=='__main__':
    torch.set_num_threads(3)
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('output')
    p.add_argument('--cap',default='lift1')
    p.add_argument('--who',choices=PAIR)
    p.add_argument('--margin',type=float,default=.73)
    run(p.parse_args())
