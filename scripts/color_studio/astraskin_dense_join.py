"""Verify joined head/neck skins, hair transparency and unusual head-to-trunk poses."""
import argparse,json
import numpy as np
from astraskin_dense_neck import (W,PAIR,OUT,Reader,body,Skin,ready,head,norm,to_np,coefficients,cv2,
                                  length,render,vertex_normals,Surface,position)
from atlas_inventory import load
from scipy.spatial import cKDTree
from closest import evaluate

def material_primitive(a,j):
    return next(pr for mesh in a.g.gltf['meshes'] for pr in mesh['primitives'] if pr['material']==j)
def cap(a):
    j=12
    p=material_primitive(a,j)
    att=p['attributes']
    points=a.g.accessor(att['POSITION'])
    uv=a.g.accessor(att['TEXCOORD_0'])
    f=a.g.accessor(p['indices']).reshape(-1,3).astype(np.int32)
    mat=a.g.gltf['materials'][j]
    tex=load(a.g,mat['pbrMetallicRoughness']['baseColorTexture']['index'])
    hh,ww=tex.shape[:2]
    alpha=tex[...,3]
    cutoff=mat['alphaCutoff']*255
    # Conservative region includes every triangle touching any point
    # lower than the limit, all UV interiors and a 6 texel mip margin.
    results=[]
    for threshold in np.arange(1.56,1.78,.01):
        faces=f[np.min(points[f,1],axis=1)<=threshold]
        hit=np.zeros_like(alpha)
        px=np.rint(uv*[ww,hh]-.5).astype(np.int32)
        for tr in faces:cv2.fillConvexPoly(hit,px[tr],1)
        hit=cv2.dilate(hit,np.ones((13,13),'B'))
        samples=alpha[hit!=0]
        results.append(dict(y=round(threshold*1000),faces=int(len(faces)),maxAlpha=int(samples.max()),passed=int((samples>=cutoff).sum()),tested=len(samples)))
    print('mask',cutoff,'earliest surviving triangle',next((r for r in results if r['passed']),None),flush=True)
    return results
def distance(b,q,first,second,f,limit):
    points=np.flatnonzero(first)
    faces=f[second[f].all(1)]
    ids,remap=np.unique(faces,return_inverse=True)
    surf=Surface(b[ids],remap.reshape(-1,3).astype(np.int32))
    dist=evaluate(np.ascontiguousarray(q[:,ids].astype(float)),surf.f,surf.nodes,
                  np.ascontiguousarray(q[:,points].astype(float)))[:,:,0]
    # At a finite patch's rim, the nearest triangle can be edge-on. Reject
    # candidates whose nearest point is on any of the patch's open edges.
    e=np.sort(np.concatenate([faces[:,[0,1]],faces[:,[1,2]],faces[:,[0,2]]]),axis=1)
    e,ct=np.unique(e,axis=0,return_counts=True)
    rim=e[ct==1]
    fence=np.unique(rim)
    stats=[]
    for j,d in enumerate(dist):
        test=np.flatnonzero((d<0)&(d>-limit))
        if len(test):
            r=cKDTree(q[j,fence]).query(q[j,points[test]])[0]
            test=test[r>abs(d[test])+1.]
        stats.append(dict(depth=round(float(-d[test].min()),3),count=int(len(test)),
                          center=np.round(b[points[test[np.argmin(d[test])]]],1).tolist()) if len(test)
                     else dict(depth=0.,count=0))
    return stats
def gaps(a,rows):
    ix,f,slot=body(a)
    b=1000*a.p[ix]
    x,y,z=b.T
    if a.who==PAIR[0]:
        nape=(abs(x)<105)&(y>1400)&(y<1553)&(z<-10)
        occ=(abs(x)<95)&(y>1592)&(z<-19)&(y<1730)
        chin=(abs(x)<65)&(y>1554)&(y<1598)&(z>97)
        chest=(abs(x)<143)&(y>1340)&(y<1498)&(z>40)
        pairs=[('cranium',occ,nape),('mandible',chin,chest)]
    else:
        strap=(x>42)&(x<118)&(y>1458)&(y<1546)&(z>-10)&(z<107)
        arm=(x>122)&(x<165)&(y>1444)&(y<1514)&(z>32)&(z<102)
        pairs=[('strap',strap,arm)]
    reader=Reader(a,'set100')
    m=reader.matrices(rows)
    w=coefficients(a,m,2)
    field=Skin(a,ix,device='cpu',normals=False)
    # Localize in torso coordinates to keep sub-millimetre precision.
    q=to_np(field.evaluate(a.canonical(m,'Spine2'),w,False)[0])*1000.
    results={int(row):{} for row in rows}
    for label,one,two in pairs:
        for name,first,second in [('source',one,two),('target',two,one)]:
            stats=distance(b,q,first,second,f,48.)
            for row,s in zip(rows,stats):
                if s['count']:
                    results[int(row)][label+'_'+name]=s
    for k,v in results.items():
        if v:print(k,v,flush=True)
    return results
def attachment_normal(a,k,m,normal):
    ans=np.zeros((len(m),len(k.p),3),'f')
    for j in np.unique(k.J):
        w=np.sum(np.where(k.J==j,k.w,0.),axis=1)
        ix=np.flatnonzero(w>1.e-7)
        ans[:,ix]+=(normal[ix]*w[ix,None])@m[:,j,:3,:3].transpose(0,2,1)
    return norm(ans)
def seam(a,rows,out):
    from film_check import motions
    b=head(a)
    p=material_primitive(a,7)
    ln=a.g.accessor(p['attributes']['NORMAL'])
    delta,nearest=cKDTree(b.p).query(a.P)
    raw=np.flatnonzero(delta<1.e-6)
    idx=np.unique(a.welded[raw])
    raw=a.first[idx]
    close=nearest[raw]
    print('shared',len(idx),'max deviation',np.max(delta[raw])*1000,'mm','max DQS',np.max(a.D[raw]),flush=True)
    stats=dict(shared=len(idx),peakDistance=float(np.max(delta[raw])*1000),delta={})
    body_norm=a.N[raw]
    h_norm=ln[close]
    for key in ['POSITION','NORMAL']:
        by_shape=np.max(length(a.morphs(key)[:,idx]),axis=1)
        top=np.flatnonzero(by_shape>1.e-7)
        head_change=[]
        for tr in p.get('targets',[]):
            if key in tr:
                part=a.g.accessor(tr[key])[close]
                head_change.append(float(np.max(length(part))))
        stats['delta'][key]=dict(body={a.names[i]:float(by_shape[i]) for i in top},head=head_change)
        print(key,'morphs at border',len(top),by_shape.max(),'head',head_change)
    angle=lambda a,b:np.degrees(np.arccos(np.sum(norm(a)*norm(b),-1).clip(-1,1)))
    print('rest normal P0/95/100',np.percentile(angle(body_norm,h_norm),[0,95,100]),flush=True)
    data=Reader(a,'set100')
    mat=data.matrices(rows)
    X=coefficients(a,mat,2)
    labels,M,U=motions(a,['staged34'])
    check=np.concatenate([mat,M]);coeff=np.concatenate([X,U])
    labels=list(map(str,rows))+labels
    field=Skin(a,idx,device='cpu')
    ds=[]
    for j in range(0,len(check),60):
        c=a.canonical(check[j:j+60],'Neck')
        q,n=map(to_np,field.evaluate(c,coeff[j:j+60]))
        v=b.evaluate(c,close)
        h=np.einsum('bnijk,nk,ni->bnj',c[:,b.J[close],:3,:3],h_norm,b.w[close],optimize=True)
        da=angle(n,h)
        ds.append(np.stack([length(q-v).max(1)*1000,da.max(1),np.median(da,axis=1)],1))
    ds=np.vstack(ds)
    for key,s in [('dense',slice(0,len(rows))),('staged',slice(len(rows),None))]:
        stats[key]=dict(rows=len(ds[s]),maxDist=float(ds[s,0].max()),maxAngle=float(ds[s,1].max()),
                        medianAngle=float(np.median(ds[s,2])),peakLabel=labels[s][np.argmax(ds[s,1])])
        print(key,stats[key],flush=True)
    if out:
        ix,f,slot=body(a)
        mid=Skin(a,ix,device='cpu')
        Q,N=map(to_np,mid.evaluate(mat,X))
        bound_feat=np.concatenate([f,b.f+len(ix)]).astype(np.int32)
        head_positions=b.evaluate(mat)
        head_normals=attachment_normal(a,b,mat,ln)
        for j,row in enumerate(rows):
            v=np.concatenate([Q[j],head_positions[j]])
            game=np.concatenate([N[j],head_normals[j]])
            geo=vertex_normals(v,bound_feat)
            R=mat[j,a.idx['Spine2'],:3,:3]
            joint=position(mat[j],a.jp)
            center=.72*joint[a.idx['Neck']]+.28*joint[a.idx['Head']]
            stills=[]
            for label,n in [('authored',game),('geometric',geo)]:
                takes=[]
                for yaw in [-54,0,54,150]:
                    r=np.radians(yaw)
                    frame=render(v,n,bound_feat,np.zeros(len(bound_feat)),center,R@np.array([np.sin(r),-.23,np.cos(r)]),R[:,1],.259,321,1)
                    cv2.putText(frame,f'{label} {yaw}',(9,21),cv2.FONT_HERSHEY_DUPLEX,.44,(93,195,247),1,cv2.LINE_AA)
                    takes.append(frame)
                stills.append(np.hstack(takes))
            assert cv2.imwrite(str(OUT/f'{a.tag}-{row}-join.png'),np.vstack(stills))
    return stats
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('actor',choices=PAIR)
    p.add_argument('tag')
    p.add_argument('--views',action='store_true')
    o=p.parse_args()
    model=ready(o.actor,o.tag)
    if model.who==PAIR[0]:
        report=dict(cap=cap(model),gaps=gaps(model,np.r_[15597:15606,57115:57124,53190]))
    else:
        report=dict(gaps=gaps(model,np.r_[53547:53554]),seam=seam(model,np.array([53550,53190,15601,57119,47174]),o.views))
    (OUT/(o.tag+'-join.json')).write_text(json.dumps(report,indent=2))
