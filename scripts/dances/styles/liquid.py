"""Liquid: one wave that never stops, handed from fingertips to shoulders to knees."""
label, prefix = 'Liquid', 'liquid'
tempo, poster = 100, 'liquid-snakes'
HOME = dict(stance=.16, open=14, bend=.06)
SIDE = dict(U=(.9, -.05, .2), F=(.95, -.05, .15), P=(0, -1, .1))


def arm_waves(m):
    m.groove(bounce=.012)
    m.arm_wave(0, 4, 'L').arm_wave(4, 8, 'R')
    for t, k in ((0, 0), (1, 1), (2.4, 0), (3.4, -1), (4.6, -1), (6, 0), (7, 1)):
        m.weight(t, .5 * k, 'flow').head(t, 'flow', yaw=20 * k, roll=5 * k).chest(t, 'flow', side=.5 * k, roll=4 * k)


def body_waves(m):
    m.body_wave(0, 2.2).body_wave(4, 6.2, up=True)
    m.arm('B', 0, U=(.4, -.9, .15), F=(.15, -.7, .7), ease='flow').arm('B', 1, U=(.6, -.7, .4), F=(.2, .1, 1), H=(.2, -.5, .8), ease='flow').arm('B', 2.4, U=(.45, -.85, .05), F=(.2, -.8, .5), H=(.3, 0, 1), ease='flow')
    m.arm('B', 4, U=(.45, -.85, .1), F=(.2, -.7, .7), ease='flow').arm('B', 5.4, U=(.7, -.1, .6), F=(.3, .7, .6), H=(.4, -.1, .8), ease='flow').arm('B', 6.6, U=(.7, -.5, .3), F=(.4, -.3, .85), H=(.4, .5, .7), ease='flow')
    m.weight(1, .3, 'flow').weight(5, -.3, 'flow').hand('B', 0, 'soft')


def rail(m):
    m.groove(bounce=.014)
    # The hands chase each other along a sideways figure of eight.
    import math
    for i in range(16):
        a = i / 16 * 2 * math.pi
        x, y, z = .34 * math.sin(a), 1.32 + .15 * math.sin(2 * a), .3 + .05 * math.cos(2 * a)
        dx, dy = .34 * math.cos(a), .3 * math.cos(2 * a)
        n = math.hypot(dx, dy)
        for s, k, late in (('L', 1, 0), ('R', -1, .5)):
            m.reach(s, (i / 2 + late) % 8, (x * k + .03, y + (.05 if s == 'L' else -.05), z), elbow=(1, -.45, 0), H=(k * dx / n * .75, dy / n * .6, .6), P=(0, -1, .3), ease='flow')
        m.chest(i / 2, 'flow', yaw=16 * math.sin(a), roll=5 * math.sin(a)).head(i / 2, 'flow', yaw=22 * math.sin(a), pitch=4 - 7 * math.sin(2 * a)).weight(i / 2, .6 * math.sin(a), 'flow')
    m.hand('B', 0, 'soft')


def snakes(m):
    m.groove(bounce=.02, sway=4)
    import math
    for i in range(17):
        t = i / 2
        for s, shift in (('L', 0), ('R', math.pi)):
            a = t * math.pi / 2 + shift
            m.arm(s, t, U=(.9, .25 * math.sin(a), .25), F=(.85, .55 * math.sin(a - .9), .3), H=(.8, .85 * math.sin(a - 1.8), .2), P=(0, -1, .1), ease='flow', lag=0)
            m.key(f'shrug.{s}', t, 9 * max(0, math.sin(a + .7)), 'flow')
        m.chest(t, 'flow', side=.45 * math.sin(t * math.pi / 2), roll=5 * math.sin(t * math.pi / 2)).head(t, 'flow', roll=-6 * math.sin(t * math.pi / 2 - .4), yaw=8 * math.sin(t * math.pi / 2))
    m.step('L', 2, .2, .02, 18, lift=.04).step('R', 4, .2, .02, 18, lift=.04).step('L', 6, .16, 0, 14, lift=.04).step('R', 8, .16, 0, 14, lift=.04).hand('B', 0, 'soft')


def rising(m):
    m.bend(0, .2, 'flow').bend(2, .1, 'flow').bend(4, .04, 'flow').bend(6, .01, 'flow').heel('B', 6.2, 24, 'soft', 1.5).heel('B', 8, 0, 'soft', .8)
    m.hips(0, 'flow', z=-.03, pitch=10).hips(1.4, 'flow', z=.06, pitch=-12).hips(3, 'flow', z=0, pitch=0).chest(0, 'flow', pitch=26, pop=-.8).chest(2.2, 'flow', pitch=10, pop=-.4).chest(3.2, 'flow', pitch=-4, pop=1).chest(5, 'flow', pitch=-6, pop=.2)
    m.head(0, 'flow', pitch=24).head(3, 'flow', pitch=16).head(4.4, 'flow', pitch=-22).head(6.5, 'flow', pitch=-14)
    m.arm('B', 0, U=(.35, -.9, .25), F=(.1, -.9, .4), ease='flow').arm('B', 3, U=(.75, -.35, .4), F=(.3, -.75, .5), H=(.2, -.9, .3), ease='flow').arm('B', 4.4, U=(.8, .5, .2), F=(.4, .3, .8), H=(.3, -.6, .7), ease='flow')
    m.arm('B', 5.6, U=(.45, .95, .1), F=(.2, .95, .2), H=(.3, .4, .8), ease='flow').arm('B', 6.4, U=(.35, 1, 0), F=(.05, 1, 0), H=(0, 1, -.1), P=(0, 0, 1), ease='flow').arm('B', 7.3, U=(.85, .2, .2), F=(.7, .1, .5), H=(.7, .5, .3), ease='flow').hand('B', 0, 'soft').hand('B', 6, 'splay').hand('B', 7.4, 'soft')


def ripple(m):
    m.step('L', 0, .28, .03, 22, w=0).step('R', 0, .28, .03, 22, w=None).bend(0, .15, 'fall', .3).chest(0, 'bang', .25, pop=1.3, pitch=-6).head(0, 'bang', .25, pitch=-14).shrug(0, 12, ease='bang')
    m.arm('B', 0, **SIDE, ease='bang').hand('B', 0, 'splay').hand('B', 1, 'soft').chest(1, pop=-.3, pitch=6).head(1.2, pitch=4).shrug(1, 0, ease='soft')
    # The hit runs out along both arms, comes back, and drops through the body.
    for i in range(9):
        import math
        u = i / 8
        hump = lambda j: .19 * math.exp(-(((.68 - j) - (-.1 + u * 1.05)) / .22) ** 2)
        joints = hump(0), hump(.16), hump(.428), hump(.682)
        m.ripple('B', .5 + 2 * u, joints).ripple('B', 4.5 - 2 * u, joints)
    m.body_wave(4.4, 6.4)
    m.arm('B', 5.4, U=(.7, -.6, .3), F=(.35, -.5, .8), H=(.3, .2, .9), ease='flow').arm('B', 6.6, U=(.5, -.8, .1), F=(.2, -.6, .75), ease='flow').arm('B', 7.4, U=(.6, -.3, .6), F=(-.5, .1, .8), ease='flow')


def rapids(m):
    m.groove(bounce=.016, rate=2)
    for i in range(4):
        m.arm_wave(i * 2, i * 2 + 2, 'LR'[i % 2], height=.2)
        k = 1 if i % 2 == 0 else -1
        m.chest(i * 2 + .4, 'flow', side=.7 * k, yaw=6 * k).chest(i * 2 + 1.5, 'flow', side=-.7 * k, yaw=-6 * k).head(i * 2 + .4, 'flow', yaw=16 * k).head(i * 2 + 1.5, 'flow', yaw=-16 * k)
    for i, s in enumerate('LRLRLRLR'):
        m.step(s, i + 1, .18, 0, 14, lift=.03, dur=.4, w=.35)


def drift(m):
    m.groove(bounce=.018)
    m.step('L', 1, .22, .03, 20, lift=.03, dur=.7).slide('R', 2, .02, -.02, 10, dur=.9, w=-.2).arm_wave(0, 2, 'R', height=.2)
    m.turn(2.2, 4, 90, 'L', 'soft').body_wave(2, 4)
    m.turn(4.2, 6, -180, None, 'soft').step('L', 5.4, .2, .04, 18, dur=.8, w=.2).slide('R', 7, .16, 0, 14, dur=.8, w=0).turn(6.2, 8, 90, 'L', 'soft').step('L', 8, .16, 0, 14, lift=.03, dur=.6, w=0)
    m.arm('B', 3, U=(.6, -.5, .5), F=(.1, .2, 1), H=(.1, -.4, .9), ease='flow').arm('B', 4.2, U=(.8, 0, .4), F=(.85, .1, .4), ease='flow').arm_wave(4.6, 6.6, 'L', height=.18).head(1, 'flow', yaw=-16).head(3, 'flow', yaw=10, pitch=6).head(5.5, 'flow', yaw=-10, pitch=0).head(7, 'flow', yaw=8)


moves = [
    dict(id='liquid-arms', label='Arm wave relay', counts=8, energy=.45, family='flow', roles='groove calm rise', dance=arm_waves, home=HOME),
    dict(id='liquid-body', label='Body wave return', counts=8, energy=.4, family='flow', roles='calm release answer', dance=body_waves, home=dict(**HOME, facing=-42)),
    dict(id='liquid-rail', label='Rail and eight', counts=8, energy=.5, family='arms', roles='groove answer', dance=rail, home=HOME),
    dict(id='liquid-snakes', label='Twin snakes', counts=8, energy=.55, family='flow', roles='groove drive', dance=snakes, home=HOME),
    dict(id='liquid-rising', label='Rising tide', counts=8, energy=.55, family='reach', roles='rise lift suspense', dance=rising, home=HOME),
    dict(id='liquid-ripple', label='Shockwave', counts=8, energy=.9, family='hits', roles='impact drive', dance=ripple, home=HOME),
    dict(id='liquid-rapids', label='Rapids', counts=8, energy=.85, family='arms', roles='surge drive lift', dance=rapids, home=HOME),
    dict(id='liquid-drift', label='Drift and turn', counts=8, energy=.65, family='turn', roles='drive answer', dance=drift, home=HOME),
    dict(id='liquid-current', label='Undercurrent', chain='arms snakes rail ripple drift body rapids rising', energy=.65, family='flow', roles='groove drive'),
]
