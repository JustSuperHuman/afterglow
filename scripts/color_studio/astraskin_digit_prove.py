"""Audit on set163. Include staged34 and fashion148, using the actual serialized patch."""
from astraskin_digit_finish import *

def witness(z,asset,origin,tag,full=False):
    base=origin
    old=np.load(OUT/f'{base.name}-base-raw.npz')['stats']
    fit='test5-local' if base.actor=='mr-color' else 'test4'
    new=np.load(OUT/f'{base.name}-{fit}-raw.npz')['stats']
    drift=np.load(OUT/f'{base.name}-{tag}-drift.npz')
    w=np.max(abs(z.F-base.F),1)
    if not np.any(w):
        w=np.max(abs(rebind(base,'set163').F-base.F),1)
    sel=np.unique(np.r_[z.risk,np.flatnonzero(w>1.e-5),np.linspace(0,len(z.F)-1,225,dtype=int),
                        np.flatnonzero(np.min(old[:,:,0],1)<.085),np.flatnonzero(np.min(new[:,:,0],1)<.113),
                        np.flatnonzero(np.min(new[:,:,3],1)<.12),np.argsort(-drift['motion'])[:180],
                        np.argsort(-drift['normals'])[:180]])
    key=tag+'-accelerated'
    ref=collisions(z,key+'-before',asset,sel,20.,True,save=True,reverse=True)
    if full:
        plain=collisions(z,key+'-ref',asset,sel,20.,True,save=False,reverse=False)
        compare=lambda r:set(map(tuple,np.c_[r.rows,r.iv]))
        assert compare(plain)==compare(ref)
    after=collisions(z,key+'-after',asset,sel,20.,False,save=True,reverse=True)
    print('risk comparison',z.name,'before',len(ref.rows),'after',len(after.rows),'delta inverted',
          int(after.stats[:,:,1].sum()-ref.stats[:,:,1].sum()),flush=True)

def raw_units(p,edit):
    # Deliberate stress beyond the normal solver. Apply each response
    # in isolation without its driving joint change. Clear films and
    # full-skeleton validation remain the approval criteria.
    t=topology(p)
    order=p.cols
    surf=Surface(p.b[t.ids],localgraph(t.ids,p.n,p.f))
    results=[]
    for s in (None,edit):
        blk=posed_block(p,t,s)
        w=np.r_[np.eye(len(order)),-np.eye(len(order))]
        q=(blk.b+(w@blk.field[order]).reshape(len(w),-1,3))*1000.
        N=norm(blk.n+(w@blk.shade[order]).reshape(len(w),-1,3))
        stats=np.stack([metrics(q.astype('f'),N.astype('f'),*group)for group in t.parts],1)
        count=surf.count(q)
        results.append((count,stats))
    for sign,sl in ((1,slice(None,len(order))),(-1,slice(len(order),None))):
        c0,z0=results[0][0][sl],results[0][1][sl]
        c1,z1=results[1][0][sl],results[1][1][sl]
        delta=z1[:,:,1].sum(1)-z0[:,:,1].sum(1)
        worse=np.flatnonzero((c1>c0)|(delta>0))
        print('isolated',p.name,sign,'hits',c0.sum(),c1.sum(),'flips',int(z0[:,:,1].sum()),int(z1[:,:,1].sum()),
              'worse',[(str(p.names[i]),int(delta[i]),int(c1[i]-c0[i]))for i in worse[:7]],flush=True)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--bank',default='set163')
    parser.add_argument('--before',action='store_true')
    parser.add_argument('--full',action='store_true')
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--units',action='store_true')
    parser.add_argument('--local',action='store_true')
    parser.add_argument('--span',default=20.,type=float)
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side)
            asset=packed(p,args.label)
            z=marked(rebind(p,args.bank))
            if args.units:raw_units(z,asset)
            if args.check:witness(z,asset,p,args.label,actor==PAIR[0]and side==SIDES[0])
            if args.full:
                key=args.label+('-control' if args.before else '')+('-local' if args.local else '')
                collisions(z,key,asset,span=0. if args.local else args.span,before=args.before,save=True,reverse=True)
            del p,asset,z
            gc.collect()
