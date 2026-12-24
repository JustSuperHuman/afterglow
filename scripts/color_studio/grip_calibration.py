"""Prepare optional hand travel profiles tied to each character's mesh."""
from studio import Model,W,PAIR,SIDES
from finger_contact import fit_pads
from finger_settle import options
import argparse,json,numpy as np

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('output')
    p.add_argument('--tag',default='trial52')
    p.add_argument('--preset',default='precision')
    o=p.parse_args()
    target=W/'work'/o.output
    target.mkdir(exist_ok=True,parents=True)
    for who in PAIR:
        a=Model(who,o.tag)
        config=options(a,o)[o.preset]
        assert len(config) in (13,14)
        profile=dict(GripTravel=[config])
        for side in SIDES:
            f=fit_pads(a,side,1)
            radii=np.array(f[6:])[:,4:]
            print(who,side,'minimum radii',radii.min(0),flush=True)
            assert (radii>0.).all()
            profile[side+'MiddlePad']=f
        dest=target/f'{who}-travel.json'
        assert not dest.exists()
        dest.write_text(json.dumps(profile,allow_nan=False))
        del a
