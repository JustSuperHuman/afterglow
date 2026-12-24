"""Neutral light side-by-side clay surface, real normals and a common local camera."""
from astraskin_upper_test import *
from clay import render
def show(p,label,d,sel=None,px=244,kind='close'):
    if sel is None:
        sel=([17757,53618,3464,35201,p.dense+1272,p.hinge+158]if p.side=='Left'else
             [15637,48792,54032,18189,p.dense+1258,p.hinge+158])
    rows=np.asarray(sel)
    t=SimpleNamespace(ids=np.arange(p.n),index=np.arange(p.n))
    original=Poses(p,t.ids).transform(rows,fast=True)
    revised=posed_block(p,t,d).transform(rows,fast=True)
    m=Surface(p.b,p.f);f,area=tables(p)[2:]
    sign=p.sign
    panels=[]
    for r,key in enumerate(rows):
        q=original[0][r];n=original[1][r]
        x,y=m.pairs(q)
        mask=length(p.b[x].mean(1)-p.b[y].mean(1))<150.
        k=np.unique(np.c_[x[mask],y[mask]])
        if not len(k):
            ratio,_=sparse_sign(q[None],n[None],f,area)
            a=w=arm_weights(p)
            ratio[:,w[f].mean(1)<.20]=2.
            k=p.f[ratio.argmin()]
        center=q[k].mean(0)
        if key>=p.hinge:center=q[int(np.argmin(length(p.offset-[75.,-78.,86.])))];
        middle=p.pt[key]*.32+.68*center
        axis=np.array([[-.35*sign,-.20,1.],[.28*sign,-.48,1.],[-.65*sign,-.24,-1.]])
        width=[322.,175.,246.]
        if kind=='close':axis=axis[:2];width=width[:2]
        if kind=='rear':
            axis=np.array([[.79*sign,-.33,-1.],[-.62*sign,-.68,-1.]])
            width=[284.,193.]
        if kind=='under':
            axis=np.array([[-.12*sign,-1.,.41],[.29*sign,-1.,-.44]])
            width=[223.,167.]
        tiles=[]
        for j,Z in enumerate(axis):
            for variant,data in enumerate((original,revised)):
                v,b=data[0][r],data[1][r]
                cam=middle if j==0 else center
                pic=render(v,b,p.f,np.zeros(len(p.f)),cam,norm(Z),np.array([0.,1.,0.]),width[j],px,aa=2)
                title=(str(key)if key<p.dense else source_name(p,key).split('/',1)[1])
                title+='   '+('Source'if variant==0 else'Revised')
                cv2.rectangle(pic,(0,0),(px,21),(21,21,19),-1)
                cv2.putText(pic,title,(6,15),cv2.FONT_HERSHEY_SIMPLEX,.42,(235,227,211),1,cv2.LINE_AA)
                tiles.append(pic)
        panels.append(np.hstack(tiles))
    dest=OUT/f'{p.name}-{label}-{kind}.png'
    cv2.imwrite(str(dest),np.vstack(panels));print(dest,flush=True)
if __name__=='__main__':
    parser=select_arguments();parser.add_argument('label')
    parser.add_argument('--rows',nargs='+',type=int)
    parser.add_argument('--px',type=int,default=244)
    parser.add_argument('--kinds',nargs='+',default=['close'])
    options=parser.parse_args()
    for side in options.sides:
        p=upper(side,keys='all')
        d=result(p,options.label)
        for key in options.kinds:show(p,options.label,d,options.rows,options.px,key)
        del p,d
        gc.collect()
