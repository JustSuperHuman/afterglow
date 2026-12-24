"""Trace small folds to control blend, skin map or joint path separately."""
from knuckles import *
from hands import inputs
from batched_response import coefficients
from clay import render,vertex_normals
import cv2

def one(a,m,w,side,digit='Pinky',px=310):
    hand=side+'Hand'
    p=select(a,digit,side)
    h=a.head(hand+digit+'2')
    m=a.canonical(m,hand+digit+'1')
    surf=Surface(p.p,p.faces)
    body=Skin(a,p.ix,normals=False)
    co=w.copy()
    own=np.array(p.cols)
    reduced=w*0
    reduced[:,own]=w[:,own]
    static=np.zeros_like(co)
    posed=[]
    control=body.fields[0]
    def result(name,c):
        q=to_np(body.evaluate(m,c,False)[0])
        r,I=scan(1000.*q,surf,np.arange(len(q)))
        print(a.who,side,digit,name,'cross',len(r),'poses',len(np.unique(r)),flush=True)
        posed.append((name,q[0]))
    result('rig',w)
    result('digit only',reduced)
    result('skin',static)
    result('other',w-reduced)
    body.d.fill_(1.)
    result('DQS',static)
    body.d.fill_(0.)
    result('LBS',static)
    strips=[]
    for label,q in posed:
        up=np.array([0.,1.,0.])
        n=vertex_normals(q,p.faces)
        e,t=surf.pairs(q*1.e3)
        strength=np.zeros(len(q))
        strength[e]=-1.;strength[t]=1.
        hot=strength[p.faces].mean(1)
        panels=[]
        for axis in ([0,.13,1.],[0,-1.,.33],[.03,-.17,-1.]):
            img=render(q,n,p.faces,hot,h,np.array(axis),up,.042,px,aa=1)
            panels.append(img)
        img=np.vstack(panels)
        cv2.putText(img,label+' '+str(len(t)),(9,24),cv2.FONT_HERSHEY_DUPLEX,.57,(24,204,255),1,cv2.LINE_AA)
        strips.append(img)
    cv2.imwrite(str(W/'review'/f'{a.who}-{side}-{digit}-trace.png'),np.hstack(strips))
def compare(tags):
    torch.set_num_threads(3);set_num_threads(5)
    for who in PAIR:
        strips=[]
        for tag in tags:
            a=ready(who,tag)
            m,w,l=bank(a,'palm2')
            side='Left';digit='Pinky'
            p=select(a,digit,side)
            surf=Surface(p.p,p.faces)
            h=a.head(side+'Hand'+digit+'2')
            raw=[3575,3780,1104]
            frames=a.canonical(m[raw],side+'HandPinky1')
            Q=to_np(Skin(a,p.ix,normals=False).evaluate(frames,w[raw],False)[0])
            tiles=[]
            for q in Q[:1]:
                n=vertex_normals(q,p.faces)
                e,t=surf.pairs(q*1.e3)
                col=np.zeros(len(q));col[e]=-1.;col[t]=1.
                for axis in ([0.,.12,1.],[0.,-1.,.33],[.05,-.10,-1.]):
                    u=np.array([0.,1.,0.])
                    img=render(q,n,p.faces,col[p.faces].mean(1),h,np.array(axis),u,.038,268,aa=2)
                    tiles.append(img)
            strip=np.hstack(tiles)
            cv2.putText(strip,tag+' '+str(len(t)),(8,21),cv2.FONT_HERSHEY_DUPLEX,.48,(24,204,255),1,cv2.LINE_AA)
            strips.append(strip)
            del a
        img=np.vstack(strips)
        cv2.imwrite(str(W/'review'/f'{who}-{tags[-1]}-finger.png'),img)
def main():
    torch.set_num_threads(3);set_num_threads(5)
    for who in PAIR:
        a=ready(who,'summit3')
        m,w,l=bank(a,'palm2')
        for side in ['Left']:
            data=json.loads((W/'metrics'/f'{who}-arcadia1-{side}-palms.json').read_text())
            rows=np.unique([int(k)for k,v in data.items() if 'Pinky-Pinky'in v['groups']])
            sel=np.r_[3575,np.setdiff1d(rows,[3575])]
            one(a,m[sel],w[sel],side)
        del a
if __name__=='__main__':
    import sys
    if len(sys.argv)>1:compare(sys.argv[1:])
    else:main()
