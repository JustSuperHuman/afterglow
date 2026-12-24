"""Exact animation-frame contacts between painted hands, equipment and floor."""
from cycle import soles
from grasp import sets
from bend_view import ready
from studio import *
from setlist import programs
import argparse,torch,json
def inspect(who,tag,opt):
    a=ready(who,tag)
    config=np.load(W/'work'/opt.grips/who/'grips.npz')
    meta={}
    hands={}
    for side in SIDES:
        ids,g=sets(a,side)
        hands[side]=(Skin(a,ids,device='cpu',normals=False),g)
    for slug in [m.slug for m in programs[who]]+['switch']:
        data=dict(np.load(W/'perform'/opt.cap/who/(slug+'.npz')))
        m,w,p=data['mat'],data['w'],data['gear']
        height=soles(a,data)*1000.
        gear=data['kit'].tolist()
        print(who,slug,'feet',height.min(0).round(3),height.max(0).round(3),flush=True)
        entry={'floor':height.tolist()}
        meta[slug]=entry
        if not gear:continue
        bar=len(gear)==1
        for side in SIDES:
            body,g=hands[side]
            column=0 if bar or side=='Left'else 1
            target=p[:,column]
            center=target[:,:3,3]
            axis=norm(target[:,:3,1])
            radius=config['radius'][2 if bar else column]
            q=np.concatenate([to_np(body.evaluate(m[i:i+14],w[i:i+14],False)[0])for i in range(0,len(m),14)])
            D=q-center[:,None]
            h=(D*axis[:,None]).sum(-1)
            r=np.linalg.norm(D-h[...,None]*axis[:,None],axis=-1)
            distance=(r-radius)*1000.
            part=np.stack([distance[:,g==k].min(-1)for k in range(6)],axis=1)
            entry[side]=part.tolist()
            print(side,'min distance mm',part.min(0).round(2),'peak',part.max(0).round(2),'touching <1mm',int((distance<1).sum(axis=1).max()),flush=True)
    (W/'metrics'/f'{who}-{tag}-{opt.cap}-contact-fit.json').write_text(json.dumps(meta))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('cap')
    p.add_argument('--grips',default='grasp1')
    p.add_argument('--who',choices=PAIR)
    opt=p.parse_args()
    torch.set_num_threads(4)
    for who in ([opt.who]if opt.who else PAIR):
        inspect(who,opt.tag,opt)

