"""Paired squat views and true-scale overlays of the nine medial knee edges."""
import cv2
from astraleg_fold import *
from astraleg_views import plates
from astraleg_glidecheck import file_for
from clay import render,raster


def draw_close(v,n,f,marked,rest,camera,px):
    mid,axis,up,width=camera
    right=norm(np.cross(up,axis))
    top=norm(np.cross(axis,right))
    basis=np.stack([right,top,axis],axis=1)
    xy=(v-mid)@basis*px/width
    xy[:,0]+=px/2
    xy[:,1]=px/2-xy[:,1]
    shade=np.zeros(len(f),'f')
    img=render(v,n,f,shade,mid,axis,up,width,px,aa=2)
    depth,_=raster(xy.astype('f'),f.astype('i'),(n@basis).astype('f'),shade,px,px)
    edges=np.unique(np.sort(np.vstack([f[:,[0,1]],f[:,[0,2]],f[:,[1,2]]]),axis=1),axis=0)
    project=xy[edges].mean(1)
    row=np.rint(project[:,1]).astype(int).clip(0,px-1)
    col=np.rint(project[:,0]).astype(int).clip(0,px-1)
    visible=(project[:,2]>depth[row,col]-1.7)&((n[edges]@axis).mean(1)>.12)
    lines=img.copy()
    screen=np.rint(xy[:,:2]).astype(int)
    for i,j in edges[visible]:
        cv2.line(lines,tuple(screen[i]),tuple(screen[j]),(37,42,52),1,cv2.LINE_AA)
    img=cv2.addWeighted(img,.61,lines,.39,0.)
    d=np.linalg.norm(v[marked[:,0]]-v[marked[:,1]],axis=1)
    ratios=d/rest
    for i,j in marked:
        cv2.line(img,tuple(screen[i]),tuple(screen[j]),(24,35,47),5,cv2.LINE_AA)
    for i,j in marked:
        cv2.line(img,tuple(screen[i]),tuple(screen[j]),(74,203,255),2,cv2.LINE_AA)
    return img,'%d below 35%%      Minimum %.1f%%'%(int((ratios<.35).sum()),100.*ratios.min())


def run(opt):
    a=ready(WHO,'joint19')
    labels,m,w=motions(a,['staged19'])
    src=BASE/'legAstraFold'/'legAstraFold.json'
    raw=np.asarray([item['raw'] for item in json.loads(src.read_text())])
    ids,f=region(a,'Knee',-1)
    mark=mapping(ids,len(a.p))[a.welded[raw]]
    assert np.min(mark)>=0
    rest=np.linalg.norm(a.P[raw[:,0]]-a.P[raw[:,1]],axis=1)
    t=[43,51,60]
    sel=[labels.index('staged19/squat/'+str(i))for i in t]
    frame=labels.index('staged19/squat/55')
    B,T,ang=project(a,Patch(a,'Knee',SIDE),m[sel])
    px=opt.px
    canvas=np.full((2*px+215,4*px+184,3),(27,23,21),np.uint8)
    def text(s,x,y,color=(218,215,208),sz=.51,center=False):
        font=cv2.FONT_HERSHEY_DUPLEX
        x0=x-cv2.getTextSize(s,font,sz,1)[0][0]//2 if center else x
        cv2.putText(canvas,s,(x0,y),font,sz,color,1,cv2.LINE_AA)
    text('Ms Color    /    Right knee    /    Squat',24,38,(247,242,234),.77)
    text('Gold marks the same nine edges. Each percentage compares the current length with the resting length.',24,70)
    for j,caption in enumerate(['Profile at frame 55',*[f'Medial detail at frame {i}' for i in t]]):
        text(caption,126+j*(px+10)+px//2,110,center=True,sz=.58)
    views=[]
    for i in range(2):
        if i:apply_patch(a,file_for(opt.tag))
        close=plates(a,SIDE,[(m[frame],w[frame])],[('joint',56.,14.)],px,False)[0]
        skin=Skin(a,ids)
        v,n=map(to_np,skin.evaluate(m[sel],w[sel]))
        sheets=[(close,'Original camera scale')]
        for j in range(len(sel)):
            if i==0:
                q=v[j,np.unique(mark)]
                axis=norm(n[j,np.unique(mark)].mean(0))
                mid=(q.max(0)+q.min(0))*.5
                views.append((mid,axis,T[j,:,1],opt.width*.001))
            sheets.append(draw_close(v[j],n[j],f,mark,rest,views[j],px))
        y=126+i*(px+46)
        text('After'if i else 'Before',22,y+28,(149,230,253)if i else (223,226,228),.61)
        for j,(image,caption)in enumerate(sheets):
            x=126+j*(px+10)+(px-image.shape[1])//2
            canvas[y:y+px,x:x+image.shape[1]]=image
            text(caption,126+j*(px+10)+px//2,y+px+25,center=True,sz=.52)
    out=BASE/opt.tag/'legAstraGlide.png'
    assert cv2.imwrite(str(out),canvas)
    print(out.name)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--px',type=int,default=405)
    p.add_argument('--width',type=float,default=43.)
    opt=p.parse_args()
    torch.set_num_threads(1)
    set_num_threads(1)
    run(opt)
