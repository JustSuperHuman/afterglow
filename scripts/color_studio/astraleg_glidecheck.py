"""Verify the isolated right-knee treatment against joint19 on the full library."""
from astraleg_fold import *
import gc
from astraleg_audit import captures
from astraleg_quality import outline
from pose_bank import bank
from barrier import record
from astraleg_bundle import file_sha
from touch_up import start
import shutil


def file_for(tag):
    return BASE/tag/WHO/'legAstraGlide-Right.npz'


def compare(a,path,labels,m,w):
    e,f=freeze(a)
    with np.load(path)as source:
        changed=source['ix']
        assert np.all(np.isin(changed,e.reshape(-1)))
        assert 'baseP'not in source and 'baseN'not in source
        assert np.all((a.p[changed,0]<0)&(a.p[changed,1]<a.knee+.112))
    e=e[np.isin(e,changed).any(1)]
    f=f[np.isin(f,changed).any(1)]
    ids=np.unique(np.r_[e.ravel(),f.ravel()])
    lut=mapping(ids,len(a.p))
    E=lut[e];T=lut[f]
    i,j,k=torch.from_numpy(T.T)
    l,r=torch.from_numpy(E.T)
    A=Skin(a,ids)
    rid,faces=region(a,'Knee',-1)
    redges=np.unique(np.sort(np.vstack([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1),axis=0)
    frame=labels.index('staged19/squat/55')
    initial=Skin(a,rid,normals=False)
    apply_patch(a,path)
    B=Skin(a,ids)
    revised=Skin(a,rid,normals=False)
    corner=[]
    for skin in (initial,revised):
        v=skin.evaluate(m[[frame]],w[[frame]],False)[0]
        corner.append(outline(a,SIDE,to_np(v[0])*1000.,redges,m[frame]))
    def crop(s):
        joints,inv=np.unique(to_np(s.j),return_inverse=True)
        s.j=torch.from_numpy(inv.reshape(tuple(s.j.shape)))
        return joints
    joints=crop(A);assert np.array_equal(joints,crop(B))
    length=(A.p[l]-A.p[r]).norm(dim=-1)
    area=torch.linalg.cross(A.p[j]-A.p[i],A.p[k]-A.p[i]).norm(dim=-1)
    def metrics(v,n):
        ratio=(v[:,l]-v[:,r]).norm(dim=-1)/length
        face=torch.linalg.cross(v[:,j]-v[:,i],v[:,k]-v[:,i])
        cosine=(unit(face)*unit(n[:,i]+n[:,j]+n[:,k])).sum(-1)
        strain=(.69-ratio).relu().square()+(ratio-1.3).relu().square()
        return dict(minRate=float(ratio.min()),maxRate=float(ratio.max()),
             short=int((ratio<.35).sum()),tight=int((ratio<.50).sum()),wide=int((ratio>1.65).sum()),
             reversed=int((cosine<0.).sum()),shading=int((cosine<.7071).sum()),
             collapsed=int((face.norm(dim=-1)/area<.1).sum()),
             strain=float(strain.sum()),normalLoss=float((1.-cosine).clamp_min(0.).sum()))
    records={}
    for slug in sorted(set(s.split('/')[1]for s in labels)):
        ix=np.where([s.split('/')[1]==slug for s in labels])[0]
        v,n=A.evaluate(m[ix][:,joints],w[ix])
        q,n2=B.evaluate(m[ix][:,joints],w[ix])
        dx=(q-v)*1000.
        b,c=metrics(v,n),metrics(q,n2)
        report=dict(frames=len(ix),before=b,after=c,peak=float(dx.norm(dim=-1).max()),
                    normalPeak=float((dx*n).sum(-1).abs().max()))
        records[slug]=report
        print(slug,'short',b['short'],c['short'],'tight',b['tight'],c['tight'],
          'strain',round(c['strain']-b['strain'],4),'shading',b['shading'],c['shading'],
          'reversed',c['reversed'],'max shift',round(report['peak'],4),flush=True)
    profile=np.asarray([item['profile']for item in corner])
    result=dict(edges=len(e),faces=len(f),samples=len(labels),motions=records,
                cornerBefore=corner[0]['residual'],cornerAfter=corner[1]['residual'],
                maxSampledSilhouetteChange=float(np.abs(np.diff(profile,axis=0)).max()))
    return result


def contacts(a,labels,m,w):
    ids,f=region(a,'Knee',-1)
    surf=Surface(a.p[ids],f)
    mesh=Skin(a,ids,normals=False)
    t0=time.monotonic()
    contacts={}
    for j in range(0,len(m),64):
        frame=slice(j,j+64)
        posed=to_np(mesh.evaluate(m[frame],w[frame],False)[0])*1000.
        n,_=record(posed,surf.edges,surf.f,surf.nodes,32)
        for r in np.nonzero(n)[0]:contacts[labels[j+r]]=int(n[r])
        if j and j%8192==0:
            print(j,'poses',len(contacts),'contacts',round(time.monotonic()-t0,1),'sec',flush=True)
    result=dict(samples=len(m),intersections=sum(contacts.values()),contacts=contacts)
    print(len(m),'poses',result['intersections'],'intersections',list(contacts.items())[:2],flush=True)
    return result


def publish(opt,path,check):
    assert check['patch']==file_sha(path) and check['source']==opt.src
    assert check['staged19']['samples']==1320 and check['sweep38']['samples']==38830
    assert all(check[key]['intersections']==0 for key in ('staged19','sweep38'))
    assert all(r['after']['short']==0 and r['after']['reversed']==0 for r in check['quality']['motions'].values())
    _,folder=start(WHO,opt.src,opt.tag)
    shutil.copyfile(path,folder/path.name)
    assert file_sha(folder/path.name)==check['patch']
    print('published',opt.tag,path.name,check['patch'],flush=True)


def run(opt):
    torch.set_num_threads(opt.threads);set_num_threads(opt.threads)
    path=file_for(opt.tag)
    if opt.publish_only:
        publish(opt,path,json.loads((BASE/opt.tag/'legAstraGlideCheck.json').read_text()))
        return
    a=ready(WHO,opt.src)
    check=dict(source=opt.src,patch=file_sha(path))
    labels,m,w=motions(a,['staged19'])
    check['quality']=compare(a,path,labels,m,w)
    print('profile',check['quality']['cornerBefore'],check['quality']['cornerAfter'],
          check['quality']['maxSampledSilhouetteChange'],flush=True)
    def save():
        (BASE/opt.tag/'legAstraGlideCheck.json').write_text(json.dumps(check,indent=2))
    save()
    for key in opt.takes:
        if key!='staged19':m,w,labels=captures(a,key)
        check[key]=contacts(a,labels,m,w)
        save()
        del m,w,labels
    if opt.publish:
        del a
        gc.collect()
        publish(opt,path,check)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--src',default='joint19')
    p.add_argument('--takes',nargs='*',default=['staged19','sweep38'])
    p.add_argument('--threads',type=int,default=3,choices=[1,2,3])
    p.add_argument('--publish',action='store_true')
    p.add_argument('--publish-only',action='store_true')
    opt=p.parse_args()
    assert opt.tag.isalnum()and opt.tag.startswith('legAstra')
    run(opt)
