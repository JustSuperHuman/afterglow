"""Exercise blocking. Project rigged body, head and equipment through the exact editorial lenses."""
from studio import *
from setlist import *
from contact_check import body,Glb
from scipy.spatial import ConvexHull
import torch,sys,json
def project(points,view):
    target,az,el,span,lens=view
    az,el=np.radians([az,el])
    origin=np.array(target)[[0,2,1]]*[1,1,-1]
    mat=np.array([[np.cos(az),0,-np.sin(az)],[-np.sin(az)*np.sin(el),np.cos(el),-np.cos(az)*np.sin(el)],[np.sin(az)*np.cos(el),np.sin(el),np.cos(az)*np.cos(el)]])
    v=(points-origin)@mat.T
    dist=lens/36*span
    return v[:,:2]/(1.-v[:,2:]/dist)/span*[1920,-1920]+[540,960]

def kit_mesh(src):
    g=Glb(src)
    pts=np.vstack([g.accessor(pr['attributes']['POSITION']) for pr in g.gltf['meshes'][0]['primitives']])
    return pts[ConvexHull(pts).vertices]

def select(tag,who,label,suffix,step=3,stride=8):
    a=Model(who,tag)
    read,part=body(a,stride,'cpu')
    src=W/'perform'/label/who
    dst=W/'work'/suffix/who
    dst.mkdir(exist_ok=True,parents=True)
    for slug in sorted(set(slug_for(move,j)for move in programs[who]for j in [0,1])):
        clip=dict(np.load(src/(slug+'.npz')))
        props=[kit_mesh(src/(n+'.glb'))for n in clip['kit'].tolist()]
        ids=np.unique(np.r_[np.arange(0,len(clip['mat']),step),len(clip['mat'])-1])
        points=[]
        for i in range(0,len(ids),8):
            ix=ids[i:i+8]
            q=read(clip['mat'][ix],clip['w'][ix])
            for k,j in enumerate(ix):
                # Body reduced to its exterior convex hull. Entire surface stays within it.
                v=q[k]
                out=[v[ConvexHull(v).vertices]]
                for n,x in enumerate(props):
                    R=clip['gear'][j,n]
                    out.append(x@R[:3,:3].T+R[:3,3])
                points.append(np.concatenate(out))
        np.savez(dst/(slug+'.npz'),**{str(i):np.array(q,'f')for i,q in zip(ids,points)})
        print('cache',who,slug,flush=True)

def limits(who,suffix):
    data={}
    for move in programs[who]:
        for j in range(4):
            slug=slug_for(move,j)
            with np.load(W/'work'/suffix/who/(slug+'.npz'))as clip:
                e=[]
                for i in clip.files:
                    v=project(clip[i],track(who,move,j,int(i)/119))
                    lo=v.min(0);hi=v.max(0)
                    e.append([lo[0],1080-hi[0],lo[1],1920-hi[1]])
                name=slug+'_'+str(j+1)
                margins=np.rint(np.min(e,0)).astype(int).tolist()
                data[name]=dict(margin=margins,frame=np.array(clip.files)[np.argmin(e,0)].astype(int).tolist())
                print(who,name,' '.join(str(x) for x in margins),flush=True)
    (W/'metrics'/(who+'-framing-'+suffix+'.json')).write_text(json.dumps(data,indent=2))

if __name__=='__main__':
    torch.set_num_threads(4)
    suffix,*opts=sys.argv[1:]
    for who in PAIR:
        if opts:select(opts[0],who,opts[1],suffix,*[int(i)for i in opts[2:]])
        limits(who,suffix)
