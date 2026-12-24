"""Waacking: arms that whip over the shoulders, a disco strut under them, and a pose for the camera."""
label, prefix = 'Waacking', 'waack'
tempo, poster = 118, 'waack-double'
HOME = dict(stance=.13, open=16, bend=.04)
# One whirl: the elbow stays high while the forearm goes in, over the head and out.
WHIRL = [dict(U=(.85, .2, .3), F=(-.65, -.55, .5), P=(0, 0, -1)), dict(U=(.75, .5, .35), F=(-.75, .6, .3), P=(0, -1, 0)),
         dict(U=(.75, .65, .05), F=(-.05, 1, -.15), P=(0, 0, 1)), dict(U=(.95, .3, .1), F=(.95, .3, .15), P=(0, 0, 1), H=(.9, -.3, .3))]
REST = dict(U=(.55, -.75, .1), F=(.5, -.5, .55), H=(.8, 0, .5))


def whirl(m, s, start, length=1., turns=1):
    for k in range(turns):
        for i, pose in enumerate(WHIRL):
            m.arm(s, start + length * (k + (i + 1) / 4), **pose, ease='flow', lag=.04)


def basic(m):
    m.groove(bounce=.025, rate=1, sway=3)
    for i in range(8):
        s, k = ('L', 1) if i % 2 == 0 else ('R', -1)
        if i % 2 == 0:
            m.step(s, i + 1, .24, .02, 20)
        else:
            m.step(s, i + 1, .24, .02, 20)
        m.tap('R' if s == 'L' else 'L', i + 1.55 if i < 7 else .55, .07, -.03, 10, dur=.4)
        m.arm(s, i, U=(.8, -.35, .3), F=(.45, -.55, .6), ease='flow')
        whirl(m, s, i)
        m.arm(s, (i + 1.5) % 8, U=(.85, -.1, .2), F=(.7, -.35, .4), P=(0, -1, 0), ease='flow')
        m.chest(i + 1, 'soft', .6, roll=7 * k, yaw=9 * k).head(i + 1, 'soft', .5, yaw=20 * k, pitch=-5).hips(i + 1, 'soft', .6, roll=-8 * k)
    m.hand('B', 0, 'fan')


def double(m):
    m.groove(bounce=.025)
    for t in (0, 1):
        m.arm('B', t, U=(.75, -.4, .4), F=(-.2, -.7, .6), ease='flow')
        whirl(m, 'B', t, .9)
    m.arm('B', 2, U=(.85, .5, .05), F=(.85, .5, .1), P=(0, 0, 1), H=(.8, .1, .5), ease='whip', dur=.4)
    m.arm('L', 3, U=(.4, 1, .1), F=(-.9, .4, .06), P=(0, -1, 0), ease='whip', dur=.6).reach('R', 3, (.23, 1.0, .06), elbow=(1, .1, -.5), P=(-1, -.2, .1), H=(-.35, -.75, .55), ease='whip', dur=.6)
    m.bend(1.6, .1).step('L', 2, .32, .1, 30, w=.7).bend(2, .14, 'hit').hips(2, 'hit', roll=-9, x=.03).chest(2, 'hit', pop=.7, roll=8).head(2, 'hit', yaw=26, pitch=-10)
    m.chest(3, 'hit', pop=0, roll=-4).hips(3, 'hit', roll=8, x=-.03).head(3, 'hit', yaw=-18, pitch=0).step('L', 4, .13, 0, 16, w=0).bend(4, .04)
    m.hips(4, roll=0, x=0).head(4, yaw=0).chest(4, roll=0).hand('B', 0, 'fan').hand('B', 2, 'splay').hand('B', 3, 'fan').mirrored()


def rolls(m):
    m.groove(bounce=.018, rate=2)
    for i in range(8):
        whirl(m, 'L', i, 1.)
        for j, pose in enumerate(WHIRL):
            m.arm('R', (i + .5 + (j + 1) / 4) % 8, **pose, ease='flow', lag=.04)
        s, k = ('L', 1) if i % 2 == 0 else ('R', -1)
        m.step(s, i + 1, .15, 0, 16, lift=.05, dur=.42, w=.4, heel=14)
        m.chest(i + 1, 'soft', .5, yaw=8 * k, roll=4 * k).head(i + 1, 'soft', .5, yaw=-12 * k, pitch=-6)
    m.bend(0, .03, 'flow').bend(4, .1, 'flow').hand('B', 0, 'fan')


def disco(m):
    m.groove(bounce=.02)
    m.step('L', 0, .3, .05, 30, w=-.3).step('R', 0, .16, -.04, 20, w=None)
    m.arm('L', 0, U=(.3, -.75, .55), F=(-.85, -.4, .4), P=(0, -1, -.3), ease='whip', dur=.4).hips(0, 'hit', roll=8, x=-.04).head(0, 'hit', yaw=-20, pitch=8)
    m.arm('L', 1, U=(.75, .75, .15), F=(.7, .75, .15), P=(0, 0, 1), ease='whip', dur=.4).hips(1, 'hit', roll=-9, x=.05).head(1, 'hit', yaw=30, pitch=-12).weight(1, .5, 'hit')
    m.arm('L', 2, U=(.3, -.75, .55), F=(-.85, -.4, .4), P=(0, -1, -.3), ease='whip', dur=.4).hips(2, 'hit', roll=8, x=-.04).head(2, 'hit', yaw=-20, pitch=8).weight(2, -.3, 'hit')
    m.arm('L', 3, U=(.95, .1, .2), F=(.95, .15, .2), P=(0, -1, 0), ease='whip', dur=.4).hips(3, 'hit', roll=-9, x=.05).head(3, 'hit', yaw=34, pitch=0).weight(3, .5, 'hit').chest(3, 'hit', roll=8, pop=.5).chest(4, roll=0, pop=0)
    m.reach('R', 0, (.23, 1.0, .06), elbow=(1, .1, -.5), P=(-1, -.2, .1), H=(-.35, -.75, .55), ease='soft')
    m.hand('L', 0, 'point').hand('R', 0, 'fan').mirrored()


def strut(m):
    m.groove(bounce=.03, twist=5)
    m.air('L', .5, .1, .28, .34, 10, pitch=30, dur=.5, w=.6).step('L', 1, .12, -.12, 18, dur=.4, heel=26, w=.2).step('R', 1.5, .12, .02, 16, dur=.35, w=.6).step('L', 2, .13, .06, 16, dur=.4, w=.5, heel=0)
    m.air('R', 2.6, .12, .22, .3, 12, pitch=26, dur=.5, w=.6).step('R', 3, .24, .06, 30, dur=.35, w=.7).tap('L', 4, .1, -.1, 14, heel=34)
    m.arm('B', 0, **REST, ease='soft').arm('B', .5, U=(.8, -.1, .4), F=(.2, .8, .5), ease='whip').arm('B', 1, U=(.7, -.6, -.2), F=(.65, -.6, -.1), H=(.9, 0, 0), ease='whip')
    m.arm('L', 2, U=(.8, -.35, .3), F=(.45, -.5, .6), ease='soft')
    whirl(m, 'L', 2.2, .8)
    m.arm('R', 2.5, U=(.6, -.6, .4), F=(-.6, .2, .75), ease='soft').arm('R', 3, U=(.9, .1, .1), F=(.9, .2, .1), P=(0, 0, 1), H=(.8, -.4, .2), ease='whip')
    m.chest(.5, pitch=-4).chest(1, pitch=6, yaw=0).chest(3, roll=-8, yaw=-10, pitch=0).chest(4, roll=0, yaw=0).head(1, yaw=0, pitch=0).head(3, 'hit', yaw=-28, pitch=-6).head(4, yaw=0, pitch=0)
    m.hand('B', 0, 'fan').mirrored()


def lift(m):
    m.groove(bounce=.014)
    m.arm('B', 0, U=(.35, -.9, .2), F=(-.2, -.8, .5), H=(-.4, -.7, .5), ease='flow').arm('B', 2, U=(.9, -.15, .2), F=(.7, -.4, .4), P=(0, -1, 0), H=(.5, -.85, .2), ease='flow')
    m.arm('B', 4, U=(.9, .4, .1), F=(.5, .85, .1), P=(-.5, 0, .8), H=(-.2, .9, .2), ease='flow').arm('B', 5.4, U=(.35, 1, .1), F=(-.15, 1, .05), P=(-1, 0, 0), ease='flow')
    m.arm('B', 6, U=(.45, .95, 0), F=(-.75, .3, -.5), P=(0, 1, -.3), ease='flow').arm('B', 6.5, U=(.8, .4, .2), F=(.2, .95, .1), ease='flow').arm('B', 7, U=(.9, .1, .1), F=(.9, .1, .2), P=(0, 1, 0), ease='whip', dur=.4).arm('B', 7.5, U=(.7, -.5, .3), F=(.3, -.8, .5), ease='flow')
    m.bend(0, .13, 'flow').bend(5.4, .0, 'flow').bend(7, .1, 'hit').heel('B', 5.4, 26, 'soft', 1.6).heel('B', 7, 0, 'soft', .4)
    m.chest(1, 'flow', pitch=10, pop=-.4).chest(5, 'flow', pitch=-8, pop=.6).head(1, 'flow', pitch=14).head(5, 'flow', pitch=-20)
    m.weight(2, .4, 'flow').weight(4, -.4, 'flow').weight(6, 0, 'flow').hand('B', 0, 'fan')


def strike(m):
    m.lateral = .8
    m.step('L', 0, .44, .1, 40, w=.8).step('R', 0, .3, -.06, 18, w=None).bend(0, .16, 'fall', .3).hips(0, 'hit', roll=-6)
    m.arm('L', 0, U=(.8, .7, .05), F=(.75, .75, .05), P=(0, 0, 1), H=(.9, .2, .3), ease='whip', dur=.4).arm('R', 0, U=(.8, -.55, -.1), F=(.8, -.55, .05), P=(0, 0, 1), H=(.9, .1, .3), ease='whip', dur=.4)
    m.chest(0, 'hit', roll=12, pop=.9).head(0, 'hit', yaw=30, pitch=-14).hand('B', 0, 'splay').hand('B', 1.4, 'fan')
    whirl(m, 'R', 1.3, .9); whirl(m, 'L', 1.8, .9)
    m.chest(1.4, 'soft', pop=0, roll=0).head(1.6, yaw=0, pitch=0).hips(1.6, roll=0).step('L', 2, .14, .02, 16, w=0).step('R', 2.6, .14, 0, 16, dur=.4, w=.2).bend(2.4, .07)
    m.arm('B', 3, U=(.6, -.5, .6), F=(-.75, .1, .65), ease='soft').heel('L', 3.2, 28).turn(3, 4.2, 360, 'L').air('R', 3.6, .06, .28, .05, 24, pitch=34, dur=.6).step('R', 4.3, .16, 0, 18, dur=.5, w=0).heel('L', 4.3, 0)
    whirl(m, 'B', 4.3, .8); whirl(m, 'B', 5.1, .8)
    m.arm('B', 6.2, U=(.4, 1, .1), F=(-.3, 1, .05), P=(-1, 0, 0), ease='whip', dur=.4).hips(6, 'hit', roll=8, x=-.03).head(6.2, 'hit', yaw=-16, pitch=-14).chest(6.2, 'hit', roll=-6)
    m.arm('B', 7, U=(.65, -.6, .35), F=(-.3, -.1, .9), ease='soft').hips(7, roll=0, x=0).chest(7, roll=0).head(7, yaw=0, pitch=6).bend(7, .1)


def sway(m):
    m.groove(bounce=.012)
    for t, s, k in ((1, 'L', 1), (3, 'R', -1), (5, 'L', 1), (7, 'R', -1)):
        o = 'R' if s == 'L' else 'L'
        m.weight(t, .7 * k, 'flow').hips(t, 'flow', roll=-7 * k, x=.02 * k).chest(t, 'flow', roll=8 * k, yaw=6 * k).head(t, 'flow', yaw=12 * k, roll=6 * k, pitch=-4)
        m.arm(s, t, U=(.85, .1 if t < 4 else .35, .3), F=(.6, .3, .5), P=(0, 1, .2), H=(.8, -.3, .4), ease='flow').arm(o, t, U=(.4, -.8, .35), F=(-.5, -.2, .8), H=(-.6, .3, .6), ease='flow')
    m.hand('B', 0, 'fan')


moves = [
    dict(id='waack-whirl', label='Whirl and step', counts=8, energy=.7, family='footwork', roles='groove drive', dance=basic, home=HOME),
    dict(id='waack-double', label='Double whirl', counts=8, energy=.85, family='reach', roles='drive answer', mirrored=True, dance=double, home=HOME),
    dict(id='waack-rolls', label='Overhead rolls', counts=8, energy=.9, family='arms', roles='surge lift', dance=rolls, home=HOME),
    dict(id='waack-point', label='Disco point', counts=8, energy=.65, family='hits', roles='answer groove suspense', mirrored=True, dance=disco, home=HOME),
    dict(id='waack-strut', label='Soul strut', counts=8, energy=.75, family='footwork', roles='groove drive', mirrored=True, dance=strut, home=HOME),
    dict(id='waack-curtain', label='Curtain up', counts=8, energy=.5, family='reach', roles='rise lift', dance=lift, home=HOME),
    dict(id='waack-strike', label='Strike the pose', counts=8, energy=1, family='turn', roles='impact', dance=strike, home=HOME),
    dict(id='waack-sway', label='Velvet sway', counts=8, energy=.3, family='flow', roles='calm release', dance=sway, home=HOME),
    dict(id='waack-soultrain', label='Soul line', chain='double point strut -point whirl whirl rolls strike', energy=.8, family='footwork', roles='groove drive'),
]
