"""Bake a non-destructive sculpt stack into a complete GLB pair."""
from bend_view import ready
from studio import PAIR,W
from rig import write
import sys,gc
if __name__=='__main__':
    tag=sys.argv[1]
    for who in sys.argv[2:] or PAIR:
        assert not (W/tag/(who+'.glb')).exists(), 'Use a new version label'
        a=ready(who,tag)
        write(a,tag)
        del a
        gc.collect()

