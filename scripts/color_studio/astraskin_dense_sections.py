"""Small CPU-only fold diagnostics in the changing contact region."""
from astraskin_dense_fit import *
from pathlib import Path

def cache(a,opt):
    for kind in ['nape','chest']:
        p=region(a,kind)
        d=dense(a,p)
        q,n,R=current(a,p,d)
        dest=OUT/(opt.tag+'-'+kind+'.npz')
        np.savez(dest,**vars(p),q=q,n=n,R=R,k=d.w[:,p.cols],bank=d.bank,staged=d.staged)
        print('cached',dest,flush=True)
def cached(tag,kind='nape'):
    with np.load(OUT/(tag+'-'+kind+'.npz')) as f:
        p=SimpleNamespace(**{k:f[k]for k in f.files})
    p.kind=kind
    return p
def section(p,x):
    e=np.unique(np.sort(np.concatenate((p.faces[:,[0,1]],p.faces[:,[1,2]],p.faces[:,[0,2]])),axis=1),axis=0)
    b=p.b[e]
    e=e[((b[:,0,0]<x)!=(b[:,1,0]<x))&(b[:,:,2].max(1)<-6.)]
    w=(x-p.b[e[:,0],0])/(p.b[e[:,1],0]-p.b[e[:,0],0])
    def plane(q):
        z=q[e[:,0]]*(1.-w)[:,None]+q[e[:,1]]*w[:,None]
        return z
    b=plane(p.b)
    order=np.argsort(b[:,1])
    return lambda q:plane(q)[order]
def plot(p,transforms,name):
    from PIL import Image,ImageDraw,ImageFont
    size=392
    im=Image.new('RGB',(4*size,4*size),'#202A33')
    ink=ImageDraw.Draw(im)
    font=ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf',14)
    for i,r in enumerate([2,4,5,6]):
        for j,x in enumerate([-44,-23,0,37]):
            base=np.array([j*size+size*.49,i*size+size*.51])
            def pixel(pt):return tuple(np.round(base+np.array([pt[2]+53,1542-pt[1]])*3.3).astype(int))
            plane=section(p,x)
            s=plane(p.b)
            ink.text((size*j+8,size*i+8),f'{p.rows[r]}   ·   bind x={x}',fill='#E5E3DF',font=font)
            for key,(color,q) in enumerate(transforms):
                d=plane(q[r])
                for a,b,p1,p2 in zip(s,s[1:],d,d[1:]):
                    if not 1473<a[1]<1678 or length(p1-p2)>12.:continue
                    u,v=pixel(p1),pixel(p2)
                    if min(u[0],v[0])<size*j or max(u[0],v[0])>=size*(j+1):continue
                    if min(u[1],v[1])<size*i+28 or max(u[1],v[1])>=size*(i+1):continue
                    ink.line([u,v],fill=color,width=2)
                targets=[1515,1540,1570,1595,1610,1635,1660]
                for h in targets:
                    k=np.argmin(abs(s[:,1]-h))
                    u,v=pixel(d[k])
                    if size*j+4<u<size*(j+1)-6 and size*i+28<v<size*(i+1)-14:
                        ink.ellipse([u-3,v-3,u+3,v+3],fill=color)
                        if key==0:ink.text((u+4,v-12),str(h),fill=color,font=font)
    im.save(OUT/(name+'.png'))
def main():
    p=argparse.ArgumentParser()
    p.add_argument('tag')
    p.add_argument('--init',action='store_true')
    opt=p.parse_args()
    if opt.init:cache(ready('mr-color',opt.tag),opt)
    data=cached(opt.tag)
    u=fit_gate(data,data)
    d=offsets(data,SimpleNamespace(nape=7.8,occ=3.4,pitch=.599))
    alt=shifted(data.q,data.R,data.k@u,d)
    plot(data,[('#E6B467',data.q),('#ACF7F1',alt)],'sections')
if __name__=='__main__':main()
