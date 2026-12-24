"""Trace the sharp facets to visible material vertices and active controls."""
from legAstraReachFan import *
from clay import raster


def projection(p,x,cam,opt):
    mid,axis,_,up=cam
    axis=norm(axis)
    right=norm(np.cross(up,axis))
    top=norm(np.cross(axis,right))
    r=552
    z=((x-mid)@np.stack([right,-top,axis],axis=1))*r/opt.width
    z[:,:2]+=r/2
    depth,_=raster(z.astype('f'),p.faces.astype('i'),(x*0.).astype('f'),np.zeros(len(p.faces),'f'),r,r)
    idx=np.rint(z[:,:2]).astype(int).clip(0,r-1)
    valid=(depth[idx[:,1],idx[:,0]]-z[:,2])<4.
    return z[:,:2]/2.,valid


def layers(a,p):
    result={}
    for tag in ['high152','waistAstraDenseFold28']:
        folder=W/'work'/tag/a.who
        for file in folder.glob('*.npz'):
            if tag!='high152'and not file.name.startswith(tag):continue
            if not ('waist'in file.name.lower()or 'hip'in file.name.lower()or 'side'in file.name.lower()):continue
            d=dict(np.load(file))
            if 'rawIndex' not in d or 'p'not in d:continue
            vi=p.lut[a.welded[d['rawIndex']]]
            sel=vi>=0
            cols=np.array([a.names.index(k)for k in d['names']])
            dp=np.zeros((len(cols),len(p.ids),3),'f')
            dp[:,vi[sel]]=d['p'][:,sel]*1.e3
            result[file.stem]=(cols,dp)
    return result


def trace(a,r,rows,side,opt):
    m,c,y,u=air_pose(a,r,rows)
    p=center(a,side)
    q=posed(a,p,side,m,c,y,u)
    cams=cameras(a,y,side)
    pack=layers(a,p)
    edges,faces=pairs(p.faces)
    panels=[]
    hot=[]
    for j,row in enumerate(rows):
        ex=[p.bind,q.raw[j],q.src[j],q.dim[j],q.dst[j],q.fold[j]]
        pos,visible=projection(p,q.dst[j],cams[j],opt)
        center1=(127.,93.) if a.who=='ms-color'else (131.,112.)
        near=(np.abs(pos-center1)<[42.,39.]).all(1)&visible
        region=near[edges].all(1)
        ee=edges[region]
        ang=np.array([angle(face_normals(x,p.faces)[faces[region]])for x in ex])
        t=np.argsort(-ang[4])[:30]
        vc=np.unique(ee[t].ravel())
        hot.append(vc)
        vv=np.unique(ee.ravel())
        print(a.who,row,len(vv),'near',p.local[vv].min(0).round(1),p.local[vv].max(0).round(1))
        print('  30 hot edges bounds',p.local[vc].min(0).round(2),p.local[vc].max(0).round(2),'max',ang.max(1).round(2),
             'p95',np.percentile(ang,95,axis=1).round(2),'count>30',(ang>30.).sum(1))
        for i in t[:3]:print('  ',a.first[p.ids[ee[i]]],np.round(p.local[ee[i]].mean(0),1),pos[ee[i]].mean(0).round(1),np.round(ang[:,i],1))
        cols=q.live.active
        field=a.morphs()[:,p.ids[vc]]*1.e3
        response=norm1(field*u[j,:,None,None]).max(1)
        ix=np.argsort(-response)
        print('  contributions',[(a.names[i],round(u[j,i],4),round(float(response[i]),2))for i in ix[:12]])
        mid,cam,_,up=cams[j]
        flag=np.where(np.isin(p.faces,vc).any(1),.91,0.)
        tiles=[tile(p,q.dst[j],str(row),mid,cam,up,opt,col=flag)]
        for name,(cols,dp)in pack.items():
            d=np.einsum('c,cwi->wi',u[j,cols],dp,optimize=True)
            effect=norm1(d)
            if effect[vv].max()<.00001:continue
            x=q.dst[j]-np.einsum('wij,wj->wi',q.R[j],d)
            an=angle(face_normals(x,p.faces)[faces[region]])
            print('   minus',name,'max turn',round(float(an.max()),1),'p95',round(float(np.percentile(an,95)),1),
             'mm peak hot/all',round(float(effect[vc].max()),3),round(float(effect[vv].max()),3))
            if effect[vv].max()>.010:tiles.append(tile(p,x,name[:21],mid,cam,up,opt))
        for key in [side+'Hip137',side+'Hip105','Response'+side+'Hip','ResponseWaist','Response'+side+'HipAstraDense']:
            cols=np.array([i for i,n in enumerate(a.names)if key in n])
            if not len(cols):continue
            offset=np.einsum('x,xvi->vi',u[j,cols],a.morphs()[np.ix_(cols,p.ids)]*1.e3,optimize=True)
            if norm1(offset)[vv].max()<.001:continue
            x=q.dst[j]-np.einsum('wij,wj->wi',q.R[j],offset)
            an=angle(face_normals(x,p.faces)[faces[region]])
            print('   minus',key,'max turn',round(float(an.max()),1),'p95',round(float(np.percentile(an,95)),1))
            tiles.append(tile(p,x,key,mid,cam,up,opt))
        panels.append(np.hstack(tiles))
        print('',flush=True)
    pads=max(i.shape[1]for i in panels)
    dst=path(opt.out,a.who)
    assert cv2.imwrite(str(dst/('legAstraReachTrace'+side+'.png')),np.vstack([np.pad(x,((0,0),(0,pads-x.shape[1]),(0,0)))for x in panels]))
    vv=np.unique(np.concatenate(hot))
    np.savez(dst/f'legAstraReachTrace{side}.npz',raw=a.first[p.ids[vv]],xyz=p.local[vv])


if __name__=='__main__':
    opt=parser().parse_args()
    for who in opt.who:
        a=ready(who,opt.base)
        r=Reader(a,opt.bank)
        trace(a,r,np.array(opt.rows),opt.side,opt)
        del a,r
        gc.collect()
