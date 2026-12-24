"""Uncut full-rig side and rear profile proofs of the source rotation adjustment."""
from astraskin_dense_msmotion import *
from attachments import Attachment

def attached(a):
    names=['Head','Eyes','Dance eyelids','Lashes']
    part=Attachment(a,names)
    normals=[]
    for node in a.g.gltf['nodes']:
        if 'mesh' not in node or node.get('name') not in names:continue
        for prim in a.g.gltf['meshes'][node['mesh']]['primitives']:
            normals.append(a.g.accessor(prim['attributes']['NORMAL']))
    return part,np.vstack(normals)
def show(a,r,name,rows):
    k,hn=attached(a)
    block=Skin(a,device='cpu',normals=True)
    faces=np.concatenate([a.f,k.f+len(a.p)])
    frame=r.matrices(rows)
    w=complete_weights(a,frame,r.coefs(rows),r.spec['shapes'])
    m=a.canonical(np.concatenate([frame,apply(a,frame)]),'Spine2')
    q,n=map(to_np,block.evaluate(m,np.concatenate([w,w])))
    h=k.evaluate(m)
    hnorm=attachment_normal(a,k,m,hn)
    panels=[]
    for i,row in enumerate(rows):
        pivot=position(m[i,a.idx['Head']],a.jp[a.idx['Head']])
        rise=position(m[i,a.idx['Neck']],a.jp[a.idx['Neck']])
        center=pivot+.05*(pivot-rise)+np.array([.0,.024,-.026])
        colors=np.zeros(len(faces))
        cells=[]
        for yaw,yoff,width in [(88.,.10,.57),(-146.,.42,.555)]:
            for label,j in [('Source',i),('Adjusted',i+len(rows))]:
                p=np.vstack([q[j],h[j]])
                normals=np.vstack([n[j],hnorm[j]])
                t=np.deg2rad(yaw)
                axis=np.array([np.sin(t),yoff,np.cos(t)])
                view=render(p,normals,faces,colors,center,axis,np.array([0.,1.,0.]),width,384,1)
                caption=np.full((32,384,3),[27,23,21],dtype='B')
                angle=float(backward(relative(m[j],a.idx['Head'],a.idx['Neck'])))
                color=(182,185,190) if label=='Source'else (146,220,234)
                cv2.putText(caption,f'{label}     {row}     {angle:.1f} deg',(12,21),cv2.FONT_HERSHEY_DUPLEX,.49,color,1,cv2.LINE_AA)
                cells.append(np.vstack([caption,view]))
        panels.append(np.hstack(cells))
    assert cv2.imwrite(str(OUT/(name+'-profiles.jpg')),np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,96])
if __name__=='__main__':
    a,k,r=ready_ms()
    show(a,r,'studio47-nape-trial2',np.array([15601,60406,60860,62789]))
