"""Matched raking light on both sides of the rear fold and triceps silhouette."""
from astraskin_raised_audit import *
from astraskin_raised_register import pos
import os
def variants(p,prior):
    assert np.array_equal(p.f,prior.f)
    return [('148',prior.q,prior.n),('candidate',p.q,p.n)]
def compare(who,tag='152',old='148',px=286):
    folder=W/('skinAstraRaised'+tag)
    where=OUT if old=='148' else W/('skinAstraRaised'+old)
    def readfile(root):
        with np.load(root/(who+'-local.npz'))as f:return SimpleNamespace(**dict(f),who=who)
    p=readfile(folder);prior=readfile(where)
    fem=who==PAIR[1]
    scale=.883 if fem else 1.
    move='arnold' if fem else 'press'
    faces=p.f;allshade=np.zeros(len(faces),'f')
    for frame in [34,59]:
        panel=[]
        key=move+str(frame)
        j=p.names.tolist().index(key)
        for sign in [1.,-1.]:
            for ver,dq,dn in [(old,prior.q,prior.n),(tag,p.q,p.n)]:
                tiles=[]
                center=np.array([sign*224.*scale,float(p.hh)-28.*scale,10. if fem else -10.])
                for az,el in [(39.,-.15),(79.,-.18),(121.,-.12),(151.,.13),(177.,.01)]:
                    a=np.deg2rad(az)
                    ray=np.array([sign*np.sin(a),el,np.cos(a)])
                    pic=render(dq[j],dn[j],faces,allshade,center,ray,[0.,1.,0.],420.*scale,px,1)
                    header=np.full((24,px,3),[37,30,24],'B')
                    note='Left' if sign>0 else 'Right'
                    cv2.putText(header,f'{ver}  {key}  {note}  {int(az)}',(5,16),cv2.FONT_HERSHEY_DUPLEX,.404,
                                (119,214,255)if ver==tag else(181,195,203),1,cv2.LINE_AA)
                    tiles.append(np.vstack([header,pic]))
                panel.append(np.hstack(tiles))
        path=folder/(who+'-'+key+'-rake.jpg')
        assert cv2.imwrite(str(path),np.vstack(panel),[cv2.IMWRITE_JPEG_QUALITY,96])
        print(path,flush=True)
    # Measure the maximum normal change under the shoulder seam, independent of
    # light and of the frame resolutions used in the original Cycles previews.
    for key in ['curl0',move+'34',move+'45',move+'59']:
        i=p.names.tolist().index(key)
        d=p.q[i]-prior.q[i]
        e=dot(d,p.n[i])
        ans=angle(prior.n[i],p.n[i])
        sx,sy,sz=p.b.T
        for sign in [1.,-1.]:
            ix=np.flatnonzero((sx*sign>116.)&(sz<(3. if fem else -26.))&(sy>p.hh-150.))
            lo=ix[e[ix].argmin()];hi=ix[e[ix].argmax()];thr=ix[ans[ix].argmax()]
            def pair(j,v):return (round(float(v[j]),2),np.round(p.b[j],1).tolist())
            print(who,key,int(sign),'in',pair(lo,e),'out',pair(hi,e),'max normal degrees',pair(thr,ans),flush=True)
if __name__=='__main__':
    u=argparse.ArgumentParser()
    u.add_argument('tag',nargs='?',default='152')
    u.add_argument('--old',default='148')
    o=u.parse_args()
    for actor in PAIR:compare(actor,o.tag,o.old)
