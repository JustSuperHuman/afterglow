"""Fixed material-scale cross sections of real contacts hidden in the folds."""
from astraskin_digit_views import *
from astraskin_digit_fit import event

def cut(q,faces,center,basis,half):
    local=(q-center)@basis
    v=local[faces]
    z=v[...,2]
    valid=(np.min(z,axis=1)<0)&(np.max(z,axis=1)>0)
    good=np.flatnonzero(valid)
    z=z[good];v=v[good]
    c=(z*np.roll(z,-1,1))<=0.
    use=c.sum(1)==2
    a=v[use][c[use]]
    b=np.roll(v[use],-1,axis=1)[c[use]]
    t=a[:,2]/(a[:,2]-b[:,2])
    line=(a[:,:2]+t[:,None]*(b-a)[:,:2]).reshape(-1,2,2)
    pick=((line.min(1)<half).all(1)&(line.max(1)>-half).all(1))
    return line[pick],good[use][pick]

def proof(p,edit,row,title,width,index=None):
    iv=p.iv[p.rows==row]
    q,n,v,b=get_frame(p,edit,row)
    loc=event(q[iv])
    ok=loc.min(1)>1.e-7
    iv=iv[ok];loc=loc[ok]
    assert len(iv)
    # The point where the source edge pierced the nonincident triangle.
    centers=(q[iv[:,:2]]*loc[:,:2,None]).sum(1)
    dist=length(centers-centers.mean(0))
    h=dist.argmin()if index is None else index
    pair=iv[h]
    mid=centers[h]
    a,u,x,y,z=q[pair]
    depth=norm(np.cross(y-x,z-x))
    edge=norm(u-a)
    tangent=norm(np.cross(depth,edge)+.095*edge)
    right=norm(np.cross(tangent,depth))
    up=norm(np.cross(right,tangent))
    basis=np.array([right,-up,tangent]).T
    legs=p.b[pair]
    eye=np.array([legs[:2].mean(0),legs[2:].mean(0)])
    panels=[]
    for old,skin in [(True,q),(False,v)]:
        lines,ids=cut(skin,p.f,mid,basis,width/2.)
        order=p.b[p.f[ids]].mean(1)
        group=length(order[:,None]-eye).argmin(1)
        scale=3;size=345
        hi=size*scale
        img=np.full((hi,hi,3),(38,32,27),np.uint8)
        center=hi//2
        cv2.line(img,(0,center),(hi,center),(60,50,44),2,cv2.LINE_AA)
        cv2.line(img,(center,0),(center,hi),(60,50,44),2,cv2.LINE_AA)
        colors=[(241,208,104),(106,179,255)]
        for (a1,b1),flag in zip(lines,group):
            coord=lambda point:tuple(np.round(point*hi/width+center).astype(int))
            cv2.line(img,coord(a1),coord(b1),colors[flag],scale*2,cv2.LINE_AA)
        if old:cv2.circle(img,(center,center),11*scale,(219,211,200),scale,cv2.LINE_AA)
        mark=.25 if width<2 else .5
        cv2.line(img,(18*scale,hi-33*scale),(18*scale+round(hi*mark/width),hi-33*scale),(228,223,216),4,cv2.LINE_AA)
        cv2.putText(img,f'{mark:g} mm',(18*scale,hi-13*scale),cv2.FONT_HERSHEY_SIMPLEX,.46*scale,(228,224,220),scale,cv2.LINE_AA)
        cv2.putText(img,'Source'if old else'Revised',(17*scale,27*scale),cv2.FONT_HERSHEY_SIMPLEX,.56*scale,
                    (238,235,227),scale,cv2.LINE_AA)
        panels.append(cv2.resize(img,(size,size),interpolation=cv2.INTER_AREA))
    gap=np.full((size,3,3),(72,59,50),np.uint8)
    image=np.hstack([panels[0],gap,panels[1]])
    bar=np.full((44,image.shape[1],3),(24,21,19),np.uint8)
    cv2.putText(bar,title+'    '+str(row),(15,28),cv2.FONT_HERSHEY_SIMPLEX,.57,(240,234,224),1,cv2.LINE_AA)
    print(title,row,'pair',h,'of',len(iv),'span',round(float(length(eye[0]-eye[1])),3),flush=True)
    return np.vstack([bar,image])

def render_sections(label):
    plates=[]
    cases=[('mr-color','Left',17244,'Mr   Left finger crease',2.2,None),
           ('mr-color','Right',28391,'Mr   Right thumb web',1.4,None),
           ('ms-color','Left',18695,'Ms   Left palm and middle finger',3.4,None),
           ('ms-color','Right',14833,'Ms   Right thumb base',1.5,None)]
    for actor,side,row,text,width,idx in cases:
        p=read(actor,side)
        edit=packed(p,label)
        plates.append(proof(marked(p),edit,row,text,width,idx))
        del p
        gc.collect()
    cv2.imwrite(str(OUT/(label+'-sections.png')),np.vstack(plates))
if __name__=='__main__':
    render_sections(sys.argv[1])
