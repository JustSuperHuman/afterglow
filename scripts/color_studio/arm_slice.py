"""Horizontal sections through deltoid, axillary walls and arm contact."""
from armhang import *
from section import section

def panel(v,f,p,h,n):
    img=np.empty((n,n,3),np.uint8)
    img[:]=[35,28,25]
    def coord(pt):
        return np.rint((np.asarray(pt)-[174.,0.])*[n/320.,-n/320.]+n*.5).astype(np.int32)
    for i in range(-200,401,40):
        cv2.line(img,coord([i,-160.]),coord([i,160]),(51,43,40),1)
        cv2.line(img,coord([0.,i]),coord([360,i]),(51,43,40),1)
    lines=section(v,f,p,1,-h)
    for a,b in lines:
        if min(a[3],b[3])<181. or min(a[4],b[4])<-122.:color=(238,186,73)
        elif a[4]<-48.:color=(103,204,232)
        elif a[5]>5.:color=(116,178,255)
        else:color=(190,150,226)
        cv2.line(img,coord(a[[0,2]]),coord(b[[0,2]]),color,2,cv2.LINE_AA)
    cv2.putText(img,str(h),(6,n-11),cv2.FONT_HERSHEY_DUPLEX,.52,(214,226,239),1,cv2.LINE_AA)
    return img
def run(o):
    torch.set_num_threads(4);cv2.setNumThreads(3)
    s=1 if o.side=='Left'else -1
    a=ready(o.who,o.tag)
    M,w=select(a,o.keys,'pathTrialJ',o.cap)
    x,y,z=a.p.T
    mask=(a.first>=a.offsets[1])&(a.first<a.offsets[4])&(x*s>-.036)&(x*s<a.elbow+.143)&(y>a.hh-.427)
    ids=np.where(mask)[0]
    lut=np.full(len(x),-1);lut[ids]=np.arange(len(ids))
    f=lut[a.f[mask[a.f].all(1)]]
    skin=Skin(a,ids,normals=False)
    canon=lambda q:(q-[0.,a.hh,0.])*[s*1e3,1e3,1e3]
    points=canon(to_np(skin.evaluate(M,w,False)[0]))
    src=canon(a.p[ids])
    lines=[]
    for key,v in zip(o.keys,points):
        for steps in np.array_split(np.array(o.heights),2):
            r=np.hstack([panel(v,f,src,h,o.px)for h in steps])
            cv2.putText(r,key+' '+o.side,(7,19),cv2.FONT_HERSHEY_DUPLEX,.5,(88,205,244),1,cv2.LINE_AA)
            lines.append(r)
    cv2.imwrite(str(W/'review'/(o.out+'.png')),np.vstack(lines))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['out','who','tag','cap']:p.add_argument(k)
    p.add_argument('--side',default='Left')
    p.add_argument('--keys',nargs='+',default=['curl/0','curl/60'])
    p.add_argument('--px',type=int,default=293)
    p.add_argument('--heights',nargs='+',type=int,default=[76,106,130,145,168,196,225,260])
    run(p.parse_args())
