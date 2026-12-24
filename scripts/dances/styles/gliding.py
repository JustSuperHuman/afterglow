"""Gliding: the weight changes feet so quietly that the floor seems to move instead."""
label, prefix = 'Gliding', 'glide'
tempo, poster = 100, 'glide-moonwalk'
HOME = dict(stance=.085, open=6, bend=.035)
SIDE_ON = dict(**HOME, facing=62)
LOOSE = dict(U=(.3, -.95, .05), F=(.12, -.85, .45))


def moonwalk(m):
    m.lateral = .5
    m.chest(0, pitch=5).groove(chest=1.5)
    # One foot stands on its toe while the other slides back flat; they swap on the count.
    for i in range(8):
        flat, toe = ('L', 'R') if i % 2 == 0 else ('R', 'L')
        k = 1 if flat == 'L' else -1
        m.slide(flat, i + .92, .085, -.17, 6, dur=.84, ease='soft').heel(flat, i + .92, 0, 'soft', .2)
        m.slide(toe, i + .92, .085, .17, 6, dur=.84, ease='soft').heel(toe, i + .2, 36, 'soft', .25).heel(toe, i + 1.0, 30, 'soft', .4)
        m.weight(i + .5, -.35 * k, 'soft', .5).knee(toe, i + .4, -4, 'soft', .4).knee(flat, i + .4, 6, 'soft', .4)
        m.arm(flat, i + .5, U=(.3, -.9, .3), F=(.05, -.65, .75), ease='flow').arm(toe, i + .5, U=(.35, -.9, -.25), F=(.15, -.95, .2), ease='flow')
        m.chest(i + .5, 'flow', yaw=5 * k)
    m.head(0, 'flow', pitch=8, yaw=-10).head(3, 'flow', yaw=-46, pitch=10).head(5, 'flow', yaw=-46, pitch=10).hand('B', 0, 'soft')


def side_glide(m):
    m.lateral = .7
    m.groove(bounce=.006)
    # Heel of one foot and toe of the other: they open and close, and the body travels.
    for i in range(4):
        x = .05 + .085 * i
        for s, k, base in (('L', 1, .085), ('R', -1, .085)):
            m.slide(s, i + .9, k * x + base, 0, 26 if i % 2 == 0 else -8, dur=.8, ease='soft')
        lead, rear = ('L', 'R') if i % 2 == 0 else ('R', 'L')
        m.heel(rear, i + .3, 30, 'soft', .3).heel(rear, i + .95, 4, 'soft', .3).heel(lead, i + .3, 0, 'soft', .3)
        m.weight(i + .5, (.4, -.4)[i % 2], 'soft', .5)
    m.arm('L', 0, U=(.8, -.45, .25), F=(.7, -.2, .5), P=(0, -1, 0), ease='flow').arm('R', 0, U=(.55, -.75, .2), F=(-.2, -.1, 1), ease='flow')
    m.arm('L', 2, U=(.9, -.1, .3), F=(.8, .1, .4), P=(0, -1, 0), H=(.7, -.3, .4), ease='flow').arm('R', 2, U=(.6, -.6, .4), F=(-.6, .1, .8), ease='flow')
    m.chest(1, 'flow', roll=-5).chest(3, 'flow', roll=-4, yaw=-6).head(0, 'flow', yaw=0).head(1.5, 'flow', yaw=26).head(3.4, 'flow', yaw=16, pitch=4).hand('B', 0, 'soft').mirrored()


def air_walk(m):
    m.lateral = .75
    for i, s in enumerate('LRLR'):
        o, k = ('R', 1) if s == 'L' else ('L', -1)
        t = i * 2
        m.air(s, t + .7, .1, .2, .3, 8, pitch=-6, dur=.7, w=.7).air(s, t + 1.3, .1, .06, .36, 8, pitch=-16, dur=.6, w=.6).step(s, t + 2, .09, -.02, 8, dur=.7, lift=0, w=.5)
        m.slide(o, t + 1.6, .09, -.07, 8, dur=1.4).slide(o, t + 2, .09, -.02, 8, dur=.4)
        m.bend(t + .7, .02, 'flow').bend(t + 1.7, .09, 'flow')
        m.arm(o, t + 1, U=(.4, -.75, .5), F=(.1, -.2, 1), ease='flow').arm(s, t + 1, U=(.45, -.8, -.45), F=(.3, -.9, -.1), ease='flow').chest(t + 1, 'flow', yaw=12 * -k, pitch=3).head(t + 1, 'flow', yaw=4 * k, pitch=2)
    m.hand('B', 0, 'soft')


def toe_spin(m):
    m.lateral = .8
    m.step('R', 0, .3, -.06, 26, w=-.2).step('L', 0, .16, .1, 10, w=None).bend(0, .13).arm('L', 0, U=(.8, -.2, .6), F=(-.4, .1, 1), ease='soft').arm('R', 0, U=(.85, -.2, -.4), F=(.85, -.1, -.2), P=(0, -1, 0), ease='soft').chest(0, yaw=-26).head(0, yaw=0)
    m.weight(.8, .9).heel('L', 1, 40, 'soft', .4).air('R', 1.1, .02, .14, -.05, 20, pitch=36, dur=.6, w=.9).bend(1, .0, 'rise', .5).turn(.9, 3.4, 720, 'L', 'soft').arm('B', 1.3, U=(.45, -.8, .5), F=(-.75, .35, .55), ease='soft', dur=.6).chest(1, yaw=0)
    m.step('R', 3.5, .1, 0, 8, dur=.4, lift=0, w=0).heel('B', 3.6, 40, 'soft', .4).bend(4, .0).arm('B', 4, U=(.8, -.5, .1), F=(.8, -.45, .1), H=(1, .3, 0), P=(0, -1, 0), ease='hit').head(4, 'hit', yaw=-28, pitch=8)
    m.heel('B', 5.2, 0, 'soft', .6).bend(5.4, .06).arm('B', 5.4, **LOOSE, ease='soft').head(5.6, yaw=0, pitch=0)
    m.step('R', 6.2, .3, -.02, 24, lift=0, dur=.7, w=None).step('R', 7.2, .1, 0, 8, lift=0, dur=.7, w=0).arm('R', 6.2, U=(.85, -.3, .2), F=(.8, -.1, .5), ease='flow').arm('L', 6.2, U=(.5, -.75, .4), F=(-.5, -.1, .85), ease='flow').arm('B', 7.2, **LOOSE, ease='flow').hand('B', 0, 'soft').hand('B', 4, 'splay').hand('B', 5.2, 'soft')


def circle(m):
    m.lateral = .6
    m.turn(0, 8, 360, None, 'line')
    for i in range(8):
        flat, toe = ('L', 'R') if i % 2 == 0 else ('R', 'L')
        k = 1 if flat == 'L' else -1
        m.slide(flat, i + .92, .13, .1, 28 if flat == 'L' else 2, dur=.8).slide(toe, i + .92, .1, -.09, 4 if toe == 'R' else 24, dur=.8).heel(toe, i + .3, 34, 'soft', .3).heel(toe, i + 1, 8, 'soft', .35).heel(flat, i + .3, 0, 'soft', .3).weight(i + .5, .35 * k, 'soft', .5)
        m.arm('L', i, U=(.85, -.3 + .12 * (i % 2), .3), F=(.8, -.1, .5), P=(0, -1, 0), ease='flow').arm('R', i, U=(.7, -.6 + .1 * (i % 2), .3), F=(.2, -.2, .95), P=(0, -1, 0), ease='flow').bend(i, (.03, .07)[i % 2], 'flow')
    m.chest(0, roll=6, yaw=10).head(0, yaw=14, pitch=5).hand('B', 0, 'soft')


def lean(m):
    m.lateral = .8
    m.step('L', 0, .08, .04, 8).step('R', 0, .08, -.02, 8)
    # Heels nailed to the floor, the whole body tips past the toes and comes back.
    m.hips(0, 'flow', z=0, pitch=0, x=0).hips(2.4, 'flow', z=.33, pitch=23).hips(3.2, 'flow', z=.34, pitch=24).hips(5, 'flow', z=0, pitch=0).chest(2.4, 'flow', pitch=22).chest(3.2, 'flow', pitch=23).chest(5, 'flow', pitch=0)
    m.head(0, 'flow', pitch=0, yaw=-20).head(2.6, 'flow', pitch=6).head(5, 'flow', pitch=4).head(6.5, 'flow', pitch=8, yaw=-40).bend(0, .02).bend(2.8, .0, 'flow').bend(5, .03, 'flow').bend(6.4, .07, 'flow')
    m.arm('B', 0, **LOOSE, ease='flow').arm('B', 2.6, U=(.3, -.95, -.1), F=(.15, -1, 0), H=(.7, -.6, 0), P=(0, -1, 0), ease='flow').arm('B', 5, U=(.35, -.9, .1), F=(.2, -.8, .4), ease='flow').reach('R', 6.4, (.17, 1.8, .15), elbow=(1, .2, .1), H=(-.85, .15, .35), P=(0, -.9, -.3), ease='flow').arm('L', 6.4, U=(.6, -.75, .1), F=(.5, -.75, .3), H=(.9, 0, .3), ease='flow')
    m.hand('B', 0, 'soft').heel('L', 6.4, 30, 'soft', .7).heel('L', 8, 0, 'soft', .5).knee('L', 6.4, -18, 'soft', .7).knee('L', 8, 6, 'soft', .5)


def kick_freeze(m):
    m.lateral = .8
    m.step('L', 0, .1, .02, 6).step('R', 0, .13, .02, 10, w=None).heel('B', 0, 44, 'hit', .35).bend(0, .0, 'rise', .3).knee('B', 0, -6)
    m.arm('L', 0, U=(.8, -.55, .1), F=(.75, -.55, .2), H=(1, .2, 0), P=(0, -1, 0), ease='hit').reach('R', 0, (.17, 1.83, .16), elbow=(1, .2, .1), H=(-.85, .15, .35), P=(0, -.9, -.3), ease='hit').head(0, 'hit', yaw=-26, pitch=12).chest(0, 'hit', roll=6)
    m.heel('B', 1.5, 0, 'soft', .4).bend(1.5, .08).head(1.7, yaw=0, pitch=0).chest(1.6, roll=0, yaw=18)
    m.air('R', 2.4, .06, .62, .52, 4, pitch=34, dur=.55, ease='whip', w=.8).chest(2.4, 'whip', yaw=-16, pitch=-8).arm('R', 2.4, U=(.6, -.6, -.4), F=(.5, -.75, -.2), ease='whip').arm('L', 2.4, U=(.5, -.4, .75), F=(-.3, .2, .95), ease='whip')
    m.air('R', 2.9, .06, .3, .1, 10, pitch=30, dur=.4, w=.8).step('R', 3.4, .22, -.1, 26, dur=.4, w=-.1).chest(3.3, yaw=22, pitch=2).bend(3.4, .12).heel('L', 3.8, 38, 'soft', .3).turn(3.6, 5.2, 720, 'L', 'soft').arm('B', 4, U=(.45, -.8, .5), F=(-.75, .35, .55), ease='soft', dur=.5).chest(4, yaw=0).air('R', 4, .02, .13, -.03, 16, pitch=34, dur=.4, w=.9).bend(4, .01, 'rise')
    m.step('R', 5.4, .12, 0, 10, dur=.35, lift=0, w=0).heel('B', 5.5, 44, 'hit', .35).bend(5.5, 0).arm('B', 5.5, U=(.8, -.5, .1), F=(.8, -.45, .1), H=(1, .35, 0), P=(0, -1, 0), ease='hit').head(5.5, 'hit', yaw=28, pitch=6)
    m.heel('B', 6.6, 0).bend(6.8, .09).arm('B', 6.8, **LOOSE, ease='soft').head(6.8, yaw=0, pitch=10).hand('B', 0, 'splay').hand('B', 1.6, 'soft').hand('B', 5.4, 'splay').hand('B', 6.6, 'soft')


def shuffle_float(m):
    m.lateral = .5
    m.groove(bounce=.01, rate=2)
    for i in range(16):
        a, b = ('L', 'R') if i % 2 == 0 else ('R', 'L')
        t = (i + .92) / 2
        m.slide(a, t, .1, .1, 4, dur=.4).slide(b, t, .1, -.1, 18, dur=.4).heel(b, t - .2, 28, 'soft', .16).heel(b, t + .04, 4, 'soft', .2)
    for i in range(4):
        k = 1 if i % 2 == 0 else -1
        m.arm('L' if k > 0 else 'R', i * 2 + 1, U=(.85, .05, .35), F=(.75, .3, .5), P=(0, -1, 0), H=(.6, -.3, .6), ease='flow').arm('R' if k > 0 else 'L', i * 2 + 1, U=(.65, -.65, .25), F=(.3, -.35, .9), ease='flow').chest(i * 2 + 1, 'flow', yaw=9 * k, roll=5 * k).head(i * 2 + 1, 'flow', yaw=16 * k, pitch=6)
    m.hand('B', 0, 'soft')


moves = [
    dict(id='glide-moonwalk', label='Moonwalk', counts=8, energy=.6, family='footwork', roles='groove drive', dance=moonwalk, home=SIDE_ON),
    dict(id='glide-side', label='Side glide', counts=8, energy=.55, family='footwork', roles='groove answer', mirrored=True, dance=side_glide, home=HOME),
    dict(id='glide-airwalk', label='Air walk', counts=8, energy=.45, family='flow', roles='rise calm groove', dance=air_walk, home=dict(**HOME, facing=-48)),
    dict(id='glide-spin', label='Toe spin', counts=8, energy=.85, family='turn', roles='answer drive', dance=toe_spin, home=HOME),
    dict(id='glide-circle', label='Circle glide', counts=8, energy=.6, family='turn', roles='drive groove', dance=circle, home=HOME),
    dict(id='glide-lean', label='Gravity lean', counts=8, energy=.35, family='flow', roles='release calm rise suspense', dance=lean, home=SIDE_ON),
    dict(id='glide-freeze', label='Kick, spin, toe stand', counts=8, energy=1, family='hits', roles='impact', dance=kick_freeze, home=HOME),
    dict(id='glide-hover', label='Hover', counts=8, energy=.85, family='footwork', roles='surge lift drive', dance=shuffle_float, home=HOME),
    dict(id='glide-weightless', label='Weightless', chain='moonwalk side circle spin hover airwalk freeze lean', energy=.7, family='footwork', roles='groove drive'),
]
