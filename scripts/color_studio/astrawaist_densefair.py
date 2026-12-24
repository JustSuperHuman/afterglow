"""Fit local pose curvature while preserving the line of the resting garment."""
from astrawaist_dense import *
from astrawaist_flow import tangent_operator
from fit import Linear,indices,dot

torch.set_num_threads(2)
set_num_threads(2)


def fair_field(a,p,s,o):
    # Each row reproduces an affine transformation in the tangent plane.
    # The reference offset carries the actual seam relief through the pose.
    p.rest=p.L.numpy().astype(float)
    p.ref=a.N[a.first[p.ix]]
    tangent=tangent_operator(p,o.width)
    op=(sparse.eye(p.n)-tangent).tocsr()
    reliable=np.abs(op.sum(1).A.ravel())<.0001
    op.data[np.abs(op.data)<.000025]=0.
    op.eliminate_zeros()
    q=s.q.transpose(0,1).reshape(p.n,-1).numpy()
    base=op@p.p
    delta=(op@q).reshape(p.n,-1,3).transpose(1,0,2)
    delta-=np.einsum('bnij,nj->bni',s.R.numpy(),base)
    error=np.linalg.norm(delta,axis=-1)
    # Keep the quiet tissue, outer margin, and shaped waistband unchanged.
    qualifying=(p.mask>.06)&reliable
    rank=(error-.30).clip(0.)*qualifying*p.mask**.37
    # Include coverage over the entire set of affected frames. A single
    # highly folded pose should not consume the curvature budget alone.
    per_row=max(15,int(2.45*o.max_fair/len(s.sel)))
    count=min(per_row,p.n)
    cols=np.argpartition(rank,-count,axis=1)[:,-count:]
    index=np.arange(len(s.sel))[:,None]
    order=np.argsort(-rank[index,cols].ravel())
    key=order[:o.max_fair]
    rid=key//count
    vid=cols.ravel()[key]
    choose=rank[rid,vid]>.0
    rid=rid[choose];vid=vid[choose]
    if not len(rid):return
    chosen=op[vid].tocoo()
    ids=chosen.col+p.n*rid[chosen.row]
    residue=delta[rid,vid]
    amount=error[rid,vid]
    goal=residue*np.minimum(o.relief,1.25/amount)[:,None]
    weight=o.fair*p.mask[vid]*np.minimum(1.,2.7/amount)
    s.fair=SimpleNamespace(ri=chosen.row,data=chosen.data,ids=ids,residue=goal.astype('f'),
                       weight=weight.astype('f')[:,None],samples=rid*p.n+vid)
    print('  curvature constraints',len(vid),'amplitude',np.round(np.percentile(amount,[10,50,90,100]),3),flush=True)


def compressed(s,pick):
    block=getattr(s,'fair',None)
    if block is None:return None
    j=np.searchsorted(pick,block.ids)
    op=sparse.csr_matrix((block.data.astype('f'),(block.ri,j)),shape=(len(block.residue),len(pick)))
    return SimpleNamespace(A=op,At=op.T.tocsr(),L=Linear(op),weight=block.weight,
                           y=block.residue,wt=tensor(block.weight),residue=tensor(block.residue))


def score(s,q):
    block=getattr(s,'fair',None)
    if block is None:return 0.
    diff=(q-s.q).view(-1,3).numpy()
    changed=np.zeros_like(block.residue)
    np.add.at(changed,block.ri,block.data[:,None]*diff[block.ids])
    return float(np.sum((changed+block.residue)**2*block.weight))
