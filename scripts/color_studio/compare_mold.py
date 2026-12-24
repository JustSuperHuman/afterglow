"""Look at graded corrections without baking an intermediate model for each weight."""
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).parent))
from stage import *
from review_plan import shots
from mathutils.kdtree import KDTree

def render(who,folder,opts,frames,slugs,settings):
    stage=Stage(who,'match_form','cut96',*settings)
    clips={name:stage.load(name) for name in slugs}
    bo=stage.bo
    rest=np.empty((len(bo.data.vertices),3),'f')
    stage.keys[0].data.foreach_get('co',rest.ravel())
    src=W/'work'/folder/who
    base=np.load(src/'basis.npy')[:,[0,2,1]]*[1,-1,1]
    world=np.array(bo.matrix_world)
    obj=rest@world[:3,:3].T+world[:3,3]
    to_local=np.linalg.inv(world[:3,:3]).T
    def pack(rows):
        x,y,z=np.rint(rows.astype(float)*1.e6).astype(np.int64).T
        return x+(y<<21)+(z<<42)
    table=pack(base)
    order=table.argsort()
    mapping=order[np.searchsorted(table[order],pack(obj)).clip(max=len(order)-1)]
    miss=np.where(np.linalg.norm(obj-base[mapping],axis=1)>3.e-6)[0]
    print('unmatched',len(miss),flush=True)
    if len(miss):
        tree=KDTree(len(base))
        for i,v in enumerate(base.tolist()):tree.insert(v,i)
        tree.balance()
        mapping[miss]=[tree.find(q)[1]for q in obj[miss].tolist()]
    error=np.linalg.norm(obj-base[mapping],axis=1).max()
    print('registration',error,flush=True)
    assert error<1.e-5
    data=[(p.stem,dict(np.load(p))) for p in src.glob('*.npz')]
    extra=bo.shape_key_add(name='Prototype',from_mix=False)
    extra.value=1.
    out=W/'look'/folder
    for slug in slugs:
        shot=next(s for s in shots[who]if s.slug==slug)
        clip=clips[slug]
        for i in frames:
            stage.pose(slug,i)
            stage.expression(.073,.059,.114,.098)
            target=clip['camera'][i]
            if slug=='squat':target=target+[0,.07,.031]
            azimuth=shot.az
            for j,(hip,knee) in enumerate(opts):
                dp=np.zeros_like(base)
                for name,patch in data:
                    w=hip if name=='Pelvis' else knee
                    delta=np.einsum('i,inj->nj',clip['w'][i,patch['cols']],patch['p'])
                    dp[patch['ix']]+=delta[:,[0,2,1]]*[1,-1,1]*w
                extra.data.foreach_set('co',np.ascontiguousarray(rest+dp[mapping]@to_local,dtype='f').ravel())
                bo.data.update()
                stage.take(out/f'{who}-{slug}.{i}.{j}.png',(target,azimuth,shot.elev,shot.span,117))

if __name__=='__main__':
    who,tag,weights,frames,slugs,dev,px,samples=sys.argv[sys.argv.index('--')+1:]
    render(who,tag,[tuple(map(float,t.split(','))) for t in weights.split('/')],
           [int(q) for q in frames.split(',')],slugs.split(','),(int(px),int(samples),1080/562,dev=='gpu'))
