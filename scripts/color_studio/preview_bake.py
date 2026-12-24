"""Build a pair of independent preview bakes, with material layers applied
after the full sculpt stack. Never replace an existing trial."""
from studio import W,PAIR
from bend_view import ready
from rig import write
from atelier import compose
import argparse,gc
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('who',choices=PAIR);p.add_argument('src');p.add_argument('dest')
    p.add_argument('layers',nargs='*')
    o=p.parse_args()
    a=ready(o.who,o.src)
    take=o.dest+'_base' if o.layers else o.dest
    for k in [take,o.dest]:assert not (W/k/(o.who+'.glb')).exists()
    write(a,take)
    del a
    gc.collect()
    if o.layers:compose(o.who,take,o.dest,o.layers)

