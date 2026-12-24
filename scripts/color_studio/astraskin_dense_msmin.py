"""Inspect remaining internal contact and measure scalp-to-neck distances on selected frames."""
import argparse
from astraskin_dense_mscheck import *
from closest import evaluate as nearest_face
def probes(a,k,r,rows):
    ids,f=headpatch(a,k,high=1624.,width=68.,zmax=21.)
    b=k.p[ids]*1.e3
    panel=Surface(b,f)
    m=r.matrices(rows)
    q=apply(a,m)
    local=relative(m,a.idx['Head'],a.idx['Neck'])
    angles=Rotation.from_matrix(local).as_rotvec(degrees=True)
    angular=backward(local)
    new=backward(relative(q,a.idx['Head'],a.idx['Neck']))
    X=k.evaluate(a.canonical(m,'Spine2'),ids)*1.e3
    Y=k.evaluate(a.canonical(q,'Spine2'),ids)*1.e3
    for i,row in enumerate(rows):
        old,now=[panel.pairs(v)for v in (X[i],Y[i])]
        e,f=now
        if len(e):
            t=np.hstack([e,f])
            s=length(b[e].mean(1)-b[f].mean(1))
            u=np.argmax(s)
            print(int(row),'before',len(old[0]),'after',len(e),'depth span',round(s[u],2),
                  'local',angles[i].round(1).tolist(),'theta',round(angular[i],3),'new',round(new[i],3),
                  'location',np.round(b[t[u]].mean(0),2).tolist(),'ids',ids[t[u]].tolist(),flush=True)

def margins(a,k,r,rows):
    _,body,cap=regions(a,k)[1]
    y=k.p[:,1]*1.e3
    cap&=y>1591.
    bi,hi=np.flatnonzero(body),np.flatnonzero(cap)
    _,hf=submesh(k.p,k.f,cap)
    x,z=k.p[:,0]*1.e3,k.p[:,2]*1.e3
    lower=np.flatnonzero((abs(x)<60)&(z<15.)&(y>1536.)&(y<1562.))
    surf=Surface(k.p[hi]*1.e3,hf)
    block=Quick(a,bi)
    m=r.matrices(rows)
    out=apply(a,m)
    summary={'row':rows.tolist()}
    for label,mat in [('before',m),('after',out)]:
        checks=[]
        for i in range(0,len(rows),20):
            idx=rows[i:i+20]
            base=mat[i:i+20]
            q=a.canonical(base,'Spine2')
            w=complete_weights(a,base,r.coefs(idx),r.spec['shapes'])
            body_q=block.fast(q,w)*1.e3;scalp_q=k.evaluate(q,hi)*1.e3
            head_q=k.evaluate(q,lower)*1.e3
            test=np.concatenate([body_q,head_q],axis=1)
            gap=nearest_face(np.ascontiguousarray(scalp_q,float),surf.f,surf.nodes,
                             np.ascontiguousarray(test,float))[:,:,0]
            # Unsigned proximity includes finite boundaries. Signed depths
            # across an open scalp rim must not be interpreted as overlap.
            gap=abs(gap)
            checks.append(np.column_stack([gap[:,:len(bi)].min(1),gap[:,len(bi):].min(1)]))
        values=np.vstack(checks)
        summary[label]=values.tolist()
        print(label,np.round(values.min(0),3),'rows',rows[values.argmin(0)],flush=True)
    for i,row in enumerate(rows):
        if row in (15598,15601,60406,60860,61589,62110,62789):
            print(row,np.round(summary['before'][i],3),np.round(summary['after'][i],3))
    return summary
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',default='studio47')
    p.add_argument('--batch',default='trial1')
    p.add_argument('--margins',action='store_true')
    args=p.parse_args()
    a,k,r=ready_ms(args.tag)
    name=args.tag+'-nape-'+args.batch
    z=np.load(OUT/(name+'-clock.npz'))['summary']
    state=json.loads((OUT/(name+'.json')).read_text())
    joint=state['clock']['joint']
    if joint['intersecting']>0:
        tested=np.concatenate([np.arange(u,v+1)for u,v in joint['intervals']])
        probes(a,k,r,tested)
    if args.margins:
        rows=np.unique(np.r_[selected_rows(1),np.argsort(z[:,10])[:32],np.argsort(z[:,11])[:32],np.argsort(-z[:,3])[:12]])
        save_summary(name+'-margin',margins(a,k,r,rows))
