"""Pinpoint extreme strain and discontinuities in anatomical coordinates."""
import sys
from studio import *
from quality import geometry

def terms(a,row,i,side):
    pose=a.m[row:row+1]
    info=a.analyze(pose,side)
    print(' ',a.labels[row],i,(a.p[i]*1000).round().astype(int),
       'dqs',round(float(a.D[a.first[i]]),2),
       ' '.join('%s:%.2f'%(a.joints[b].replace('CC_Base_',''),w) for b,w in zip(a.J[a.first[i]],a.W[a.first[i]]) if w>.00))
    if a.p[i,1]>a.hh-.215:
        print('  arm',np.round([info[k][0] for k in ['upper-swing','upper-twist','fore-swing','fore-twist','hand-swing','hand-twist']],1))
    elif a.p[i,1]<a.hy+.1:
        print('  leg',np.round([info[k][0] for k in ['thigh-swing','thigh-twist','calf-swing','calf-twist','foot-swing','foot-twist']],1))
        
def run(a,tag):
    data=np.load(W/'metrics'/f'{a.who}-{tag}.npz')
    ids,e,tri,ze,zf,names,_=geometry(a)
    print(a.who,tag)
    for side in SIDES:
        info=a.analyze(a.m,side)
        print(side,' '.join(k.split('-')[0]+' '+str(np.round([v.min(),v.max()],1).tolist()) for k,v in info.items() if '-twist' in k))
    for k,name in enumerate(names):
        use=np.flatnonzero(ze==k+1)
        stretch=data['stretch'][use]
        hit=data['hits'][:,k]
        points=ids[e[use,0]]
        print(name, round(float(stretch.max()),2),'total bad edges',sum(stretch>2),flush=True)
        h=hit[:,3].argmax()
        i=points[stretch.argmax()]
        terms(a,h,i,'Left' if a.p[i,0]>0 else 'Right')
        use=np.flatnonzero(zf==k+1)
        dots=data['shading'][use]
        problem=ids[tri[use[dots>1],0]]
        for lab,ix in [('stretch',points[stretch>2]),('invert',problem)]:
            if len(ix):
                pts=(np.abs(a.p[ix])*1e3)
                print(' ',lab,len(ix),'median',np.percentile(pts,50,axis=0).round().astype(int),'x,y 10-90%',np.percentile(pts[:,:2],[10,90],axis=0).round().astype(int).ravel())
if __name__=='__main__':
    for tag in sys.argv[1:]:
        for who in PAIR:
            a=Model(who,tag.removesuffix('-valid')).load(tag.endswith('-valid'))
            run(a,tag)
            del a
