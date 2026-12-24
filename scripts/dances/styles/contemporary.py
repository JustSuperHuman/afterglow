"""Contemporary: long lines, contractions, spirals and leaps."""
label, prefix = 'Contemporary', 'lyric'
tempo, poster = 84, 'lyric-lunge'
HOME = dict(stance=.1, open=22, bend=.035)
SOFT = dict(U=(.4, -.9, .15), F=(.15, -.75, .5), H=(.3, -.8, .45))


def reach_up(m):
    m.step('L', 0, .14, .06, 20).step('R', 0, .12, -.06, 30)
    m.arm('L', 0, **SOFT, ease='flow').arm('L', 1.6, U=(.75, .3, .4), F=(.4, .8, .35), H=(.6, .4, .5), ease='flow').arm('L', 3, U=(.35, 1, .1), F=(.2, 1, .1), P=(-.5, 0, .8), H=(.4, .9, .1), ease='flow').arm('L', 4.6, U=(.6, .1, .8), F=(-.6, .3, .7), P=(0, -.4, -.9), H=(-.6, -.4, .6), ease='flow').arm('L', 6.3, U=(.5, -.75, .4), F=(-.35, -.5, .8), H=(-.3, -.8, .4), ease='flow')
    m.arm('R', 0, **SOFT, ease='flow').arm('R', 3, U=(.75, -.5, -.2), F=(.7, -.45, .1), H=(.9, .1, .1), P=(0, -1, 0), ease='flow').arm('R', 4.8, U=(.5, -.2, .8), F=(-.7, .1, .6), P=(0, -.4, -.9), H=(-.5, -.5, .6), ease='flow').arm('R', 6.3, U=(.5, -.75, .4), F=(-.35, -.5, .8), H=(-.3, -.8, .4), ease='flow')
    m.weight(0, -.3, 'flow').weight(3, .75, 'flow').weight(5, -.3, 'flow').heel('R', 3, 34, 'soft', 1.5).heel('R', 4.6, 0, 'soft', 1).bend(0, .06, 'flow').bend(3, .0, 'flow').bend(5, .15, 'flow').bend(7, .08, 'flow')
    m.chest(0, 'flow', pitch=2, roll=0, pop=0).chest(3, 'flow', pitch=-10, roll=-9, pop=.6).chest(5, 'flow', pitch=26, roll=0, pop=-1, yaw=-8).chest(7, 'flow', pitch=8, pop=-.3, yaw=0).head(0, 'flow', pitch=0, yaw=0).head(3, 'flow', pitch=-24, yaw=14).head(5.2, 'flow', pitch=26, yaw=-6).hand('B', 0, 'soft')


def spiral(m):
    m.lateral = .75
    m.step('R', 0, .14, -.04, 26).weight(0, .4)
    m.arm('L', 0, U=(.7, -.3, .6), F=(-.4, .2, .9), H=(-.3, 0, .9), ease='flow').arm('R', 0, U=(.8, -.35, -.2), F=(.7, -.2, .3), H=(.8, .1, .3), ease='flow').chest(0, 'flow', yaw=-24, pitch=6).head(0, 'flow', yaw=-10)
    m.bend(0, .12, 'flow').bend(2, .03, 'flow').weight(1.4, .85).air('R', 2.2, .06, .22, -.18, 30, pitch=44, dur=1, w=.9).turn(1.2, 4, 360, 'L', 'soft').heel('L', 1.6, 30, 'soft', .6)
    m.arm('L', 2.4, U=(.7, .75, .2), F=(.1, .95, .3), H=(-.2, .9, .3), ease='flow').arm('R', 2.4, U=(.75, .3, .4), F=(-.1, .6, .8), H=(-.2, .3, .9), ease='flow').chest(2.4, 'flow', yaw=14, pitch=-6).head(2.4, 'flow', yaw=16, pitch=-14)
    m.step('R', 4.2, .26, -.1, 34, dur=.7, lift=0, w=-.3).heel('L', 4.3, 0).bend(5, .2, 'flow').arm('L', 5, U=(.85, -.1, .4), F=(.7, .1, .6), H=(.6, -.3, .6), P=(0, -1, 0), ease='flow').arm('R', 5, U=(.85, -.25, -.1), F=(.85, -.1, .1), H=(.8, .3, 0), P=(0, -1, 0), ease='flow').chest(5, 'flow', yaw=-16, pitch=10, roll=-6).head(5, 'flow', yaw=-20, pitch=4)
    m.step('L', 6.6, .12, .02, 22, dur=.7, w=.4).step('R', 7.5, .14, -.04, 26, dur=.6, w=0).arm('B', 6.6, U=(.55, -.7, .4), F=(-.1, -.4, .9), ease='flow').chest(6.6, 'flow', yaw=0, pitch=4, roll=0).head(6.6, 'flow', yaw=0, pitch=6).hand('B', 0, 'soft')


def lunge(m):
    m.lateral = .8
    m.arm('B', 0, **SOFT, ease='soft', dur=.8)
    m.step('L', 1.2, .5, .06, 40, dur=.9, w=.75, lift=.05).bend(1.2, .06, 'soft', .9).bend(2, .16, 'soft', .8).heel('R', 1.6, 24, 'soft', .8)
    m.arm('L', 1.8, U=(.9, .3, .2), F=(.85, .5, .15), H=(.95, .1, .1), P=(0, -.6, .8), ease='soft', dur=1.4).arm('R', 1.8, U=(.85, -.35, -.3), F=(.85, -.35, -.2), H=(.9, 0, -.2), P=(0, -1, 0), ease='soft', dur=1.4)
    m.chest(1.8, 'soft', 1.2, roll=16, yaw=8, pop=.5).head(1.8, 'soft', 1.2, yaw=32, pitch=-6).hips(1.8, 'soft', 1, roll=-4)
    m.arm('L', 3.2, U=(.6, .8, .2), F=(-.6, .8, .1), H=(-.8, .3, .1), P=(-.2, -1, 0), ease='soft', dur=1).arm('R', 3.2, U=(.45, -.55, .7), F=(-.8, .1, .6), H=(-.8, -.1, .5), ease='soft', dur=1).chest(3.2, 'soft', 1, roll=-14, yaw=-10, pop=0).head(3.2, 'soft', 1, yaw=-14, pitch=4)
    m.step('L', 4, .1, 0, 22, dur=.8, w=0, lift=.03).heel('R', 4, 0, 'soft', .5).bend(4, .05, 'soft', .8).chest(4, 'soft', .7, roll=0, yaw=0).hips(4, 'soft', .7, roll=0).head(4, 'soft', .6, yaw=0, pitch=0).hand('B', 0, 'soft').mirrored()


def leap(m):
    m.lateral = .7
    # Land the leap on the first count, then run into the next one.
    m.jump(-.9, 0, .26, .1).step('L', 0, .16, .12, 18, dur=.4, lift=0, w=None).step('R', 0, .14, -.16, 26, dur=.4, lift=0, w=None)
    m.air('L', 7.55, .18, .3, .52, 12, pitch=48, dur=.5, w=None).air('R', 7.55, .16, .26, -.5, 26, pitch=58, dur=.5, w=None)
    m.arm('L', 0, U=(.7, .85, .1), F=(.55, .95, .1), H=(.7, .7, .1), ease='soft', dur=.6).arm('R', 0, U=(.95, .1, -.1), F=(.95, .15, 0), H=(.9, .2, 0), P=(0, -1, 0), ease='soft', dur=.6).chest(0, 'soft', pop=.7, pitch=-8).head(0, 'soft', pitch=-14, yaw=10)
    m.bend(1.2, .26, 'soft', .8).chest(1.4, 'soft', .9, pitch=30, pop=-.8).head(1.5, 'soft', .9, pitch=22, yaw=0).arm('B', 1.5, U=(.6, -.7, .4), F=(-.1, -.8, .6), H=(-.2, -.8, .5), ease='soft', dur=1)
    m.bend(3, .05, 'soft', 1.2).chest(3, 'soft', 1.2, pitch=0, pop=.3).head(3, 'soft', 1.2, pitch=-6).arm('B', 3, U=(.8, .1, .3), F=(.6, .4, .6), H=(.6, 0, .7), ease='soft', dur=1.2)
    m.step('R', 3.2, .12, .02, 22, dur=.7, w=.6).step('L', 4, .12, -.08, 20, dur=.6, w=.6).step('R', 4.7, .12, .12, 18, dur=.5, w=.6).step('L', 5.4, .12, -.04, 18, dur=.5, w=.6).step('R', 6.1, .12, .02, 18, dur=.5, w=.6).step('L', 6.7, .12, .04, 18, dur=.45, w=0)
    m.arm('B', 5, U=(.6, -.65, .35), F=(.1, -.3, .95), ease='soft', dur=1).arm('B', 6.6, U=(.7, -.65, -.3), F=(.5, -.75, .1), ease='soft', dur=1).chest(6.6, 'soft', 1, pitch=14).hand('B', 0, 'soft')


def pirouette(m):
    m.lateral = .8
    m.step('L', 0, .1, .16, 24).step('R', 0, .14, -.16, 40).bend(0, .14, 'soft', .6).weight(0, .1).arm('L', 0, U=(.55, -.3, .75), F=(-.55, .05, .85), H=(-.7, -.1, .6), P=(-.3, 0, -1), ease='soft').arm('R', 0, U=(.9, -.2, .1), F=(.85, -.1, .35), H=(.9, -.1, .2), P=(0, -.5, .8), ease='soft').chest(0, yaw=-16).head(0, yaw=0)
    m.weight(.9, .95, 'soft', .5).heel('L', 1, 42, 'soft', .45).bend(1, .0, 'rise', .5).air('R', 1.2, -.02, .42, .1, 48, pitch=40, dur=.7, w=.95).knee('R', 1.2, 46, 'soft', .5).turn(1, 4, 720, 'L', 'soft').chest(1.2, yaw=0)
    m.arm('B', 1.3, U=(.7, -.15, .65), F=(-.65, .02, .7), H=(-.8, -.1, .5), P=(-.4, 0, -.9), ease='soft', dur=.7)
    m.step('R', 4.3, .16, -.22, 40, dur=.6, lift=0, w=-.1).knee('R', 4.3, 6, 'soft', .4).heel('L', 4.4, 0, 'soft', .5).bend(4.6, .16, 'soft', .6).arm('L', 4.8, U=(.8, .6, .15), F=(.55, .8, .2), H=(.7, .5, .2), ease='soft', dur=.9).arm('R', 4.8, U=(.9, 0, .1), F=(.9, .1, .2), H=(.9, -.1, .1), P=(0, -1, 0), ease='soft', dur=.9).chest(4.8, 'soft', .8, yaw=10, pop=.4).head(4.8, 'soft', .8, yaw=14, pitch=-12)
    m.arm('B', 6.5, U=(.6, -.6, .45), F=(-.1, -.2, .95), ease='soft', dur=1.2).chest(6.4, 'soft', 1, yaw=-6, pop=0).head(6.4, 'soft', 1, yaw=0, pitch=2).bend(6.4, .06, 'soft', 1).step('L', 7, .1, .16, 24, dur=.6, w=0).hand('B', 0, 'soft')


def fall(m):
    m.lateral = .8
    m.arm('B', 0, U=(.4, .95, .1), F=(.1, 1, .1), H=(-.1, .95, .2), P=(-.7, 0, .6), ease='flow').bend(0, .0, 'flow').heel('B', 0, 22, 'soft', 1).chest(0, 'flow', pitch=-8, pop=.5, yaw=0).head(0, 'flow', pitch=-18)
    m.heel('B', 1.4, 0, 'soft', 1).step('L', 1.6, .36, .08, 38, dur=.9, w=.4).bend(3, .36, 'flow').chest(3, 'flow', pitch=48, pop=-.7, yaw=22).head(3, 'flow', pitch=24).hips(0, 'flow', pitch=0).hips(3, 'flow', pitch=22, z=-.06)
    m.arm('B', 1.8, U=(.75, .1, .5), F=(.5, -.2, .8), ease='flow').arm('L', 3, U=(.5, -.75, .45), F=(.2, -.95, .2), H=(.3, -.7, .6), P=(0, -1, 0), ease='flow').arm('R', 3, U=(.55, -.75, .4), F=(-.1, -.95, .2), H=(0, -.7, .7), P=(0, -1, 0), ease='flow')
    m.bend(4, .33, 'flow').chest(4.2, 'flow', yaw=-22, pitch=40).arm('L', 4.4, U=(.6, -.7, .45), F=(-.2, -.95, .3), H=(-.1, -.7, .7), P=(0, -1, 0), ease='flow').arm('R', 4.4, U=(.75, -.55, .3), F=(.5, -.8, .3), H=(.6, -.4, .6), P=(0, -1, 0), ease='flow')
    m.weight(3, .4, 'flow').weight(4.6, -.5, 'flow').bend(6, .07, 'flow').chest(6, 'flow', yaw=0, pitch=6, pop=0).head(6, 'flow', pitch=4).hips(6, 'flow', pitch=0, z=0).step('L', 6.4, .1, 0, 22, dur=.9, w=0).arm('B', 6.2, U=(.75, -.1, .5), F=(.3, .2, .9), H=(.3, -.2, .9), ease='flow').hand('B', 0, 'soft')


def arabesque(m):
    m.lateral = .85
    m.step('L', .1, .06, .06, 18).weight(0, .4).bend(0, .1, 'soft', .8).arm('B', 0, **SOFT, ease='soft', dur=1)
    m.weight(1.4, .95).bend(2.4, .0, 'soft', 1.4).air('R', 2.8, .1, .72, -.62, 30, pitch=74, dur=1.8, ease='soft', w=.95).hips(2.8, 'soft', 1.6, pitch=26, z=.03, yaw=-10).chest(2.8, 'soft', 1.6, pitch=-20, pop=.5).head(2.8, 'soft', 1.6, pitch=-12)
    m.arm('L', 2.8, U=(.25, .25, .95), F=(.12, .3, .95), H=(.1, .1, 1), P=(0, -1, 0), ease='soft', dur=1.8).arm('R', 2.8, U=(.9, .05, -.2), F=(.95, .1, -.1), H=(.95, -.1, 0), P=(0, -1, 0), ease='soft', dur=1.8)
    m.air('R', 4.4, .1, .76, -.62, 30, pitch=74, dur=1, w=.95).step('R', 5.8, .12, -.2, 34, dur=1, lift=0, w=-.2).hips(5.8, 'soft', 1.1, pitch=0, z=0, yaw=0).chest(5.8, 'soft', 1.1, pitch=8, pop=-.3).head(5.8, 'soft', 1, pitch=8).bend(5.9, .13, 'soft', 1)
    m.arm('B', 6, U=(.6, -.5, .55), F=(-.2, -.1, .95), ease='soft', dur=1.2).step('R', 7.4, .12, -.04, 28, dur=.7, w=0).hand('B', 0, 'soft')


def pulse(m):
    m.groove(bounce=.02, rate=1)
    for i in range(8):
        k = 1 if i % 2 == 0 else -1
        s, o = ('L', 'R') if k > 0 else ('R', 'L')
        rise = i / 7
        m.chest(i + .5, 'soft', .45, pop=.7, pitch=-4).chest(i + 1, 'hit', .35, pop=-.8, pitch=18, yaw=10 * k).head(i + 1, 'soft', .4, pitch=12 - 16 * rise, yaw=8 * k)
        m.arm(s, i + .5, U=(.8, -.1 + .8 * rise, .3), F=(.5, .3 + .6 * rise, .6), ease='soft', dur=.45).arm(s, i + 1, U=(.55, -.2 + .6 * rise, .75), F=(-.5, .4, .6), ease='soft', dur=.45).arm(o, i + .5, U=(.6, -.6 + .5 * rise, .4), F=(-.2, .1, .95), ease='soft', dur=.45)
        m.step(s, i + 1, .13, .05 * (1 if i % 4 < 2 else -1), 20, lift=.05, dur=.45, w=.5)
    m.hand('B', 0, 'soft')


moves = [
    dict(id='lyric-reach', label='Reach and release', counts=8, energy=.35, family='reach', roles='calm release rise', dance=reach_up, home=HOME),
    dict(id='lyric-spiral', label='Spiral turn', counts=8, energy=.55, family='turn', roles='groove answer', dance=spiral, home=HOME),
    dict(id='lyric-lunge', label='Side lunge', counts=8, energy=.6, family='flow', roles='groove drive', mirrored=True, dance=lunge, home=HOME),
    dict(id='lyric-leap', label='Grand leap', counts=8, energy=.95, family='reach', roles='impact drive', dance=leap, home=dict(HOME, facing=34)),
    dict(id='lyric-pirouette', label='Double pirouette', counts=8, energy=.8, family='turn', roles='drive answer', dance=pirouette, home=HOME),
    dict(id='lyric-fall', label='Fall and recover', counts=8, energy=.4, family='flow', roles='release calm', dance=fall, home=HOME),
    dict(id='lyric-arabesque', label='Arabesque', counts=8, energy=.55, family='reach', roles='rise lift suspense', dance=arabesque, home=dict(HOME, facing=-52)),
    dict(id='lyric-pulse', label='Heartbeat', counts=8, energy=.8, family='flow', roles='surge lift', dance=pulse, home=HOME),
    dict(id='lyric-phrase', label='Long phrase', chain='reach lunge spiral arabesque pulse leap pirouette fall', energy=.6, family='flow', roles='groove drive'),
]
