"""Vogue: hand performance, catwalk, duckwalk, spins and dips."""
label, prefix = 'Vogue', 'vogue'
tempo, poster = 118, 'vogue-hands'
HIP = dict(at=(.265, 1.01, .07), elbow=(1, .1, -.55), P=(-1, -.2, .1), H=(-.35, -.75, .55))


def catwalk(m):
    m.lateral = .62
    m.groove(bounce=.012)
    for t, s in enumerate('LRLR'):
        m.step(s, t + 1, .015, .09, 6, lift=.09, dur=.62, w=.8, heel=14).step(s, t + 2 if t < 3 else 4.9, .02, -.07, 8, lift=0, dur=.9, w=None)
        k = 1 if s == 'L' else -1
        m.hips(t + 1, 'soft', .8, roll=-9 * k, yaw=-12 * k, x=.035 * k).chest(t + 1, 'soft', .8, yaw=13 * k, roll=6 * k)
    m.reach('L', 0, **HIP, ease='soft').reach('L', 3.2, **HIP)
    m.arm('R', 1, U=(.75, -.35, .2), F=(.9, .25, .3), P=(0, 1, .2), H=(.9, -.2, .2), ease='whip', dur=.7)
    m.arm('R', 2, U=(.35, -.8, .3), F=(-.35, .55, .75), P=(-.5, 0, -.8), H=(-.6, .6, .3), ease='whip', dur=.7)
    m.arm('R', 3, U=(.9, .25, .1), F=(.8, .6, .1), P=(0, .3, 1), H=(1, -.1, .1), ease='whip', dur=.7)
    m.head(1, yaw=12).head(2, yaw=-8, roll=5).head(3, yaw=-22, pitch=-6).hand('B', 0, 'fan').shrug(1, L=4).shrug(3, R=8, L=0)
    m.mirrored()


def hands(m):
    m.groove(bounce=.018, sway=3)
    m.step('L', 0, .16, .05, 18).step('R', 0, .13, -.06, 26)
    m.weight(0, -.5).hips(0, roll=5, x=-.02).chest(0, roll=-5).weight(2, .5).hips(2, roll=-5, x=.02).chest(2, roll=5)
    face = [((.13, 1.62, .2), (.6, .75, .2), (.2, 0, 1)), ((.24, 1.72, .12), (.9, .4, .1), (0, .2, 1)), ((.03, 1.86, .06), (-.8, .6, 0), (0, -.3, 1)), ((-.06, 1.63, .23), (-.9, -.1, .3), (0, -.2, 1)),
            ((-.1, 1.42, .27), (-.7, -.6, .3), (0, .3, 1)), ((.08, 1.32, .33), (.3, -.7, .6), (-.4, .4, .8)), ((.25, 1.42, .3), (.8, .2, .5), (.3, .9, 0)), ((.2, 1.54, .26), (.5, .8, .2), (.3, .2, .9))]
    for i in range(16):
        at, H, P = face[i % 8]
        m.reach('R', i / 2, at, elbow=(1, -.35, .1), H=H, P=P, ease='flow')
        at, H, P = face[(i + 4) % 8]
        m.reach('L', i / 2, at, elbow=(1, -.35, .1), H=H, P=P, ease='flow')
    for t in range(4):
        m.head(t * 2, 'soft', 1.2, yaw=(-16, 14)[t % 2], roll=(7, -7)[t % 2], pitch=(-5, 3)[t % 2])
    m.hand('B', 0, 'fan')


def frames(m):
    m.groove(bounce=.012)
    side = dict(ease='snap', dur=.24)
    m.step('L', 0, .26, 0, 22, w=.3).step('R', 0, .24, 0, 22, w=None).bend(0, .1)
    m.arm('L', 0, U=(.4, 1, .1), F=(-.92, .4, .06), P=(0, -1, .1), H=(-1, 0, 0), **side)
    m.arm('R', 0, U=(.55, -.2, .75), F=(-1, 0, .15), P=(0, -1, 0), **side).head(0, 'snap', .24, yaw=-24, pitch=-4)
    m.arm('L', 1, U=(.95, .1, .2), F=(-.1, 1, .1), P=(0, 0, 1), H=(-.7, .6, 0), **side)
    m.arm('R', 1, U=(.95, .1, .2), F=(-.1, 1, .1), P=(0, 0, 1), H=(-.7, .6, 0), **side).head(1, 'snap', .24, yaw=0, pitch=-6).chest(1, 'hit', pop=.6)
    m.step('L', 2, .38, .06, 40, w=.8, dur=.5).bend(2, .2, 'hit').hips(2, 'hit', roll=-8, yaw=8)
    m.arm('L', 2, U=(.9, -.25, .2), F=(.95, .1, .1), P=(0, -1, 0), H=(.7, .7, 0), **side)
    m.arm('R', 2, U=(.3, 1, .1), F=(-.92, .4, .06), P=(0, -1, 0), H=(-1, -.1, 0), **side).chest(2, 'hit', pop=0, roll=12).head(2, 'snap', .24, yaw=30, roll=8)
    m.reach('R', 3, **HIP, **side).arm('L', 3, U=(.6, -.05, .85), F=(-.62, .75, .22), P=(0, -.2, 1), H=(-1, .1, .1), **side).head(3, 'snap', .24, yaw=-10, roll=-8, pitch=-8).chest(3, 'hit', roll=4)
    m.hand('B', 0, 'blade').step('L', 4, .24, 0, 22, w=0).bend(4, .1, 'hit').hips(4, 'hit', roll=0, yaw=0)
    m.mirrored()


def duckwalk(m):
    m.lateral = .55
    m.bend(0, .4, 'flow').groove(bounce=.05, chest=4)
    m.chest(0, pitch=10).hips(0, pitch=6, z=-.05).heel('B', 0, 42)
    for t, s in enumerate('LRLR'):
        m.air(s, t + .5, .1, .16, .4, 6, pitch=-8, dur=.5, w=.6).step(s, t + 1, .1, .13, 14, dur=.42, lift=0, w=.5, heel=40)
        m.slide(s, t + 2, .11, -.04, 16, dur=.8, heel=44)
        k = 1 if s == 'L' else -1
        m.hips(t + 1, yaw=8 * k, roll=-5 * k).chest(t + 1, yaw=-10 * k)
        m.head(t + 1, 'soft', .6, yaw=-9 * k, roll=6 * k)
    out, inn = dict(U=(.75, -.3, .55), F=(.75, .5, .4), P=(.2, .9, .3), H=(.9, -.3, .3)), dict(U=(.45, -.35, .85), F=(-.75, .5, .4), P=(-.1, -.3, -1), H=(-.5, .8, .2))
    for i in range(8):
        m.arm('L', i / 2, **(out if i % 2 else inn), ease='whip', dur=.45).arm('R', i / 2, **(inn if i % 2 else out), ease='whip', dur=.45)
    m.hand('B', 0, 'fan').mirrored()


def dip(m):
    m.lateral = .8
    m.step('R', 0, .14, -.12, 34).step('L', 0, .16, .5, 14, w=-.9).dig('L', 0, 16).weight(0, -1).bend(0, .43, 'fall', .5).heel('R', 0, 30, 'soft', .5)
    m.chest(0, 'hit', .4, pitch=-24, roll=-10, pop=.7).head(0, 'hit', .4, pitch=-26, yaw=18).hips(0, 'hit', .4, pitch=-10, z=-.02)
    m.arm('L', 0, U=(.45, .9, -.25), F=(.25, .95, -.3), P=(0, 0, 1), ease='hit').arm('R', 0, U=(.7, -.65, -.45), F=(.45, -.85, -.3), P=(0, -1, 0), H=(.8, -.1, -.4), ease='hit').hand('B', 0, 'fan')
    m.arm('L', 1, U=(.8, .55, -.1), F=(.7, .7, -.1), P=(0, 0, 1), H=(1, -.1, 0), ease='soft').bend(1, .4).bend(1.6, .43)
    # Up through the front leg, whip round, and pose.
    m.step('L', 2.5, .1, .06, 16, dur=.8, w=.6).dig('L', 2.4, 0).bend(2.6, .08, 'rise', .8).chest(2.6, 'soft', .8, pitch=4, roll=0, pop=0).head(2.6, 'soft', .8, pitch=0, yaw=0).hips(2.6, 'soft', .8, pitch=0, z=0).heel('R', 2.4, 0)
    m.arm('B', 2.7, U=(.6, -.2, .75), F=(-.7, .1, .7), P=(-.6, 0, -.7), ease='soft')
    m.air('R', 3.2, .04, .3, .04, 30, pitch=40, dur=.6).heel('L', 3, 34, 'soft', .4).turn(2.8, 4.3, 360, 'L').step('R', 4.4, .2, -.1, 30, dur=.6, w=-.2).heel('L', 4.4, 0)
    m.reach('R', 5, **HIP, ease='snap').arm('L', 5, U=(.35, 1, .1), F=(-.9, .42, .06), P=(0, -1, 0), H=(-1, 0, .1), ease='snap').hips(5, 'hit', roll=9, x=-.05).chest(5, 'hit', roll=-9).head(5, 'snap', yaw=22, roll=-6, pitch=-6)
    m.arm('L', 6, U=(.95, .1, .2), F=(.95, .15, .1), P=(0, 1, 0), H=(.8, -.6, 0), ease='whip').hips(6, roll=0, x=0).chest(6, roll=0, yaw=10).head(6, 'snap', yaw=30, roll=0)
    m.reach('B', 7, (.13, 1.6, .2), elbow=(1, .1, .1), H=(.2, 1, 0), P=(.2, 0, 1), ease='whip').head(7, yaw=0, pitch=6).chest(7, yaw=0, pitch=8).bend(7, .16).bend(8, .43, 'fall', .5)
    m.step('R', 7, .14, -.1, 30, w=-.8).step('L', 8, .16, .5, 14, dur=.6, w=None)


def cross(m):
    m.groove(bounce=.022, rate=2)
    a, b = dict(U=(.4, .95, .3), F=(-.9, .4, .1), P=(0, -.6, -.6), H=(-.9, .2, .1)), dict(U=(.85, -.4, .3), F=(.9, -.1, .3), P=(0, -1, .2), H=(.7, .6, 0))
    c, d = dict(U=(.85, .5, .1), F=(.3, .95, .1), P=(0, 0, 1), H=(.6, .7, 0)), dict(U=(.35, -.75, .5), F=(-.75, -.1, .7), P=(0, -1, 0), H=(-.8, .4, .3))
    for i in range(8):
        one, two = ((a, b), (b, a), (c, d), (d, c))[i % 4]
        m.arm('L', i / 2, **one, ease='snap', dur=.3).arm('R', i / 2, **two, ease='snap', dur=.3)
        m.head(i / 2, 'snap', .3, yaw=(-16, 16)[i % 2], roll=(5, -5)[i % 2]).chest(i / 2, 'snap', .3, yaw=(9, -9)[i % 2])
    for i, s in enumerate('LRLR'):
        m.step(s, i + 1, .15, .04 if i < 2 else -.04, 14, lift=.05, dur=.42, w=.4, heel=16)
    m.hand('B', 0, 'fan').mirrored()


def float_(m):
    m.groove(bounce=.01)
    m.step('L', 0, .11, .06, 16).step('R', 0, .11, -.06, 30)
    m.arm('L', 0, U=(.35, -.9, .2), F=(.2, -.8, .5), H=(.5, -.7, .3), ease='flow').arm('L', 1.5, U=(.8, .15, .35), F=(.55, .3, .5), P=(0, -1, 0), H=(.4, -.8, .3), ease='flow')
    m.arm('L', 3, U=(.6, .85, .15), F=(-.1, 1, .15), P=(0, -.3, 1), H=(-.6, .75, 0), ease='flow').arm('L', 4.4, U=(.9, .4, .05), F=(.95, .25, 0), P=(0, -1, .2), H=(.8, .5, 0), ease='flow')
    m.reach('R', 0, (.12, 1.35, .27), elbow=(1, -.4, 0), P=(-.3, 0, -1), H=(-.6, .75, .1), ease='flow').arm('R', 2, U=(.75, -.4, .4), F=(.7, .2, .6), P=(0, 1, .2), H=(.9, -.1, .3), ease='flow')
    m.reach('R', 4, (.15, 1.62, .18), elbow=(1, -.1, 0), P=(-.2, 0, 1), H=(.2, 1, 0), ease='flow').arm('R', 6, U=(.7, -.6, .25), F=(.5, -.6, .5), H=(.7, -.1, .4), ease='flow')
    m.arm('L', 6.4, U=(.5, -.75, .25), F=(-.2, -.3, .9), H=(-.2, .3, .9), ease='flow')
    m.weight(0, -.6, 'flow').weight(2, .5, 'flow').weight(4, .6, 'flow').weight(6, -.5, 'flow').hips(1, 'flow', roll=6).hips(3, 'flow', roll=-7).hips(5, 'flow', roll=-3).hips(7, 'flow', roll=6)
    m.chest(1, 'flow', roll=-6, yaw=-8).chest(3, 'flow', roll=8, yaw=10, pop=.4).chest(5, 'flow', roll=3, yaw=4, pop=-.3).chest(7, 'flow', roll=-6, yaw=-6, pop=0)
    m.head(1, 'flow', yaw=-12, roll=-8).head(3, 'flow', yaw=16, roll=9, pitch=-12).head(5, 'flow', yaw=6, roll=0, pitch=4).head(7, 'flow', yaw=-10, roll=-6, pitch=0)
    m.shrug(1, L=7, R=0, ease='flow').shrug(3, L=2, R=8, ease='flow').shrug(6, L=6, R=0, ease='flow').hand('B', 0, 'fan')


moves = [
    dict(id='vogue-catwalk', label='Catwalk', counts=8, energy=.6, family='footwork', roles='groove drive', mirrored=True, dance=catwalk, home=dict(stance=.05, open=8, bend=.02)),
    dict(id='vogue-hands', label='Hand performance', counts=8, energy=.5, family='arms', roles='groove answer calm', dance=hands),
    dict(id='vogue-frames', label='Face frames', counts=8, energy=.7, family='hits', roles='answer impact suspense', mirrored=True, dance=frames),
    dict(id='vogue-duckwalk', label='Duckwalk', counts=8, energy=.9, family='footwork', roles='drive', mirrored=True, dance=duckwalk),
    dict(id='vogue-dip', label='Spin and dip', counts=8, energy=1, family='turn', roles='impact', dance=dip),
    dict(id='vogue-cross', label='Cross and flick', counts=8, energy=.85, family='arms', roles='surge lift drive', mirrored=True, dance=cross),
    dict(id='vogue-float', label='Floating wrists', counts=8, energy=.3, family='flow', roles='calm release rise', dance=float_),
    dict(id='vogue-ball', label='Ballroom routine', chain='catwalk hands duckwalk frames cross -hands dip float', energy=.8, family='footwork', roles='groove drive'),
]
