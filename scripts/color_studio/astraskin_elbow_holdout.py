"""Independent checks on edited set181 frames and staged exercise grips."""
from astraskin_elbow_current import *

def changed_rows(p,old):
    assert np.array_equal(p.joint_names,old.joint_names)
    assert np.array_equal(p.raw,old.raw)
    n=p.dense
    cols=[list(p.active).index(k)for k in old.active]
    assert np.max(abs(p.field[cols]-old.field))<1.e-6
    assert np.max(abs(p.shade[cols]-old.shade))<1.e-6
    delta=np.max(abs(p.weights[:n,cols]-old.weights[:n]),1)
    anchor=np.max(abs(p.mat[:n]-old.mat[:n]),axis=(1,2,3))
    affected=np.flatnonzero((delta>1.e-6)|(anchor>1.e-6))
    return np.unique(np.r_[affected,p.risk,np.arange(47867,47917)])

def assess(p,old,label,film=True):
    rows=changed_rows(p,old)
    if film:rows=np.r_[rows,p.film[:p.staged],p.axis]
    edit=from_patch(p,label)
    p.name+='-set181'
    result=screen(p,label,edit,rows)
    print(p.name,'all cuts',len(result.rows),'all neg',int(result.stats[:,1].sum()),flush=True)
    if len(result.rows):print(np.unique(result.rows)[:33],flush=True)

if __name__=='__main__':
    parser=select_arguments()
    parser.add_argument('label')
    parser.add_argument('--no-film',action='store_true')
    args=parser.parse_args()
    for actor in args.who:
        for side in args.sides:
            p=read(actor,side,'set181')
            old=read(actor,side)
            assess(p,old,args.label,not args.no_film)
            del p,old
            gc.collect()
