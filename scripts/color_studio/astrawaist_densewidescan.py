"""Check whether compact-region flags represent local cuts or wider compression."""
from astrawaist_denseclock import *

torch.set_num_threads(2)
set_num_threads(2)


def compare(o):
    a=ready(o.who,o.reference)
    t=stacked(a,[o.layer])
    x,y,z=a.p.T
    region=((a.first>=a.offsets[1])&(a.first<a.offsets[4])&(y>a.hy-.322)&(y<a.hy+.239))
    p=measure_patch(a,SimpleNamespace(ix=np.flatnonzero(region)),0.,False)
    assert np.all(p.lut[t.ix]>=0)
    moving=np.zeros(len(a.p),bool)
    moving[t.ix]=True
    rows=np.empty(0,int)
    for key in ['bank-old','bank-new']:
        d=archive(path(a.who,o.audit,key+'.npz'))
        if 'rows' in d:rows=np.union1d(rows,d['rows'])
    m,c,l=battery(a)
    s,src,dst=target_fields(a,p,t,True)
    result=dict(base=o.reference,trial=o.layer,source='pathTrialJ',rows=len(rows))
    print('paired full hip fan',p.n,'verts',len(rows),'frames',flush=True)
    for tag,group in [('old',src),('new',dst)]:
        packed=[]
        for i in range(0,len(rows),9):
            keys=rows[i:i+9]
            mat=m[keys]
            mats=dual_skin(tensor(mat[:,:,:3,:]),tensor(quat(mat[:,:,:3,:3])),s.j,s.w,s.d)
            q,n=pose(s,group,tensor(c[keys]),mats)
            surf=p.surface
            cap=12000
            hits,iv=record(np.ascontiguousarray(to_np(q),dtype=np.float32),surf.edges,surf.f,surf.nodes,cap)
            assert hits.max()<cap
            row,j=np.where(np.arange(cap)<hits[:,None])
            edge,tri=iv[row,j].T
            ix=p.ix[np.c_[surf.edges[edge],surf.f[tri]]]
            packed.append(np.c_[keys[row],ix])
        recordset=np.concatenate(packed)
        hits=classify(a,recordset[:,0],recordset[:,1:])
        _,across=zones(a,hits['iv'],hits)
        moved=moving[hits['iv']].any(1)
        affected=np.isin(hits['cc'],hits['cc'][moved])
        center=(abs(hits['xyz'][:,0])<50.)&(hits['xyz'][:,1]<a.hy*1000.-30.)
        small=(hits['bound']<75.)&(across<10.)
        np.savez_compressed(path(a.who,o.tag,'wide-'+tag+'.npz'),**hits,affected=affected,small=small)
        rec=[]
        for k in rows:
            at=hits['rows']==k
            local=at&affected&small
            item=dict(row=int(k),clip=str(l[k]),all=int(at.sum()),broad=int((at&affected&~small).sum()),
                      local=int(local.sum()),smallTotal=int((at&small).sum()),center=int((at&center&small).sum()))
            rec.append(item)
        result[tag]=rec
        print(tag,'rows with central local components',[(u['row'],u['local']) for u in rec if u['local']],flush=True)
    for x,y in zip(result['old'],result['new']):
        if y['local']!=x['local'] or y['row'] in (4993,5071,5135):
            print(y['row'],y['clip'],'crossed',x['all'],y['all'],'local',x['local'],y['local'],
                  'broad',x['broad'],y['broad'],flush=True)
    path(o.who,o.tag,'wide.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--who',default='ms-color')
    ap.add_argument('--reference',default='figure177')
    ap.add_argument('--layer',required=True)
    ap.add_argument('--audit',required=True)
    compare(ap.parse_args())
