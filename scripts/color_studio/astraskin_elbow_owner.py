"""Comparison of the Block Party transition with a common arm-relative camera."""
from astraskin_elbow_current import *
def demonstrate(label):
    rows=np.arange(47889,47895)
    px=239
    groups=[]
    for actor in PAIR:
        p=read(actor,'Left','set181')
        prev=read(actor,'Left')
        edit=from_patch(p,label)
        cameras=[np.asarray(v)for v in ([.96,.04,-.32],[-.96,.04,-.32])]
        cols=[]
        for ref,v,hdr in [(prev,None,'set163'),(p,None,'set181')]+([(p,edit,'corrected')]if edit is not None else []):
            q,n=frame(ref,rows,v)
            z=metrics(q,n,*tables(ref))
            for cam in cameras[:1]:
                panels=[]
                for i,row in enumerate(rows):
                    key=actor[:2].capitalize()+' '+hdr+'  '+str(row)+'  '+str(round(ref.theta[row],1))
                    panels.append(panel(ref,key,q[i],n[i],cam,289.,px,marked=hdr=='set163'))
                cols.append(np.vstack(panels))
            print(actor,hdr,len(rows),'ratio',z[:,0].round(4),flush=True)
        groups.append(np.hstack(cols))
        del p,prev
        gc.collect()
    dest=OUT/f'set181-{label}-BlockParty.png'
    cv2.imwrite(str(dest),np.hstack(groups))
    print(dest)
if __name__=='__main__':
    import sys
    demonstrate(sys.argv[1])
