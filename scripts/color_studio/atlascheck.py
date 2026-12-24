"""Measure overlap and positional consistency of a material's UV coordinates."""
from field import *
from atelier import *
who=PAIR[1]
a=Model(who,'original',weld=False)
p,uv,f=data(a.g,7)
p2,u2,f2=data(a.g,5)
x,y,z=p.T
sel=(z>131)&(abs(x)<69)&(y>1570)&(y<1760)
area=np.linalg.norm(np.cross(p[f[:,1]]-p[f[:,0]],p[f[:,2]]-p[f[:,0]]),axis=1)/2
q=uv[f]
area_uv=abs((q[:,1,0]-q[:,0,0])*(q[:,2,1]-q[:,0,1])-(q[:,1,1]-q[:,0,1])*(q[:,2,0]-q[:,0,0]))/2.
print('uv area',area_uv.sum(),np.percentile(area_uv,[0,5,25,50,75,95,99,100]), 'uv density', np.percentile((8192*np.sqrt(area_uv/np.maximum(.000001,area)))[sel[f].all(1)],[1,10,25,50,75,90,99]))
print('head',sel.sum(),'UV area of face',area_uv[sel[f].all(1)].sum(),'tri-size',area_uv.max())
for i in np.argsort(-area_uv)[:4]:print(i,'3d',p[f[i]].mean(0).round(2),'UV',uv[f[i]].round(3))
for withlid in [False,True]:
 if withlid:field,m=raster(np.vstack([uv,u2]),np.vstack([f,f2+len(p)]),np.vstack([p,p2]),4096)
 else:field,m=raster(uv,f,p,4096)
 k=np.nonzero(sel[f].all(1))[0]
 uvv=q[k].mean(1)
 active=sample(m,uvv)>0
 d=np.linalg.norm(sample(field,uvv)-p[f[k]].mean(1),axis=1)
 print('eyelids',withlid,'share',np.mean(active),'error',np.percentile(d[active],[0,50,75,90,99,100]), 'bad',np.count_nonzero((d>1)&active))
for t in ['07-color','07-rough','07-normal']:
 im=cv2.imread(str(W/'layers'/who/'head1'/(t+'.png')))
 print(t,np.percentile(sample(im,uvv),[0,10,50,90,100],axis=0))

