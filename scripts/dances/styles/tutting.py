"""Tutting: right angles that lock on the count, from the shoulders down to the fingers."""
label, prefix = 'Tutting', 'tut'
tempo, poster = 100, 'tut-box'
UP, DOWN, OUT, IN, FWD = (0, 1, 0), (0, -1, 0), (1, 0, 0), (-1, 0, 0), (0, 0, 1)
BACK = (0, 0, -1)
LOCK = dict(ease='snap', dur=.24)
OVER = dict(U=(.3, 1, .08), F=(-.93, .38, .04))  # the forearm lies flat just above the head


def king(m):
    m.groove(bounce=.018)
    m.arm('L', 0, U=OUT, F=UP, H=OUT, P=UP, **LOCK).arm('R', 0, U=OUT, F=DOWN, H=OUT, P=DOWN, **LOCK).head(0, 'snap', .22, yaw=34)
    m.arm('L', 1, U=OUT, F=DOWN, H=OUT, P=DOWN, **LOCK).arm('R', 1, U=OUT, F=UP, H=OUT, P=UP, **LOCK).head(1, 'snap', .22, yaw=-34)
    m.arm('B', 2, U=OUT, F=UP, H=IN, P=DOWN, **LOCK).head(2, 'snap', .22, yaw=0)
    m.arm('L', 3, U=(.55, 0, .85), F=IN, H=UP, P=BACK, **LOCK).arm('R', 3, U=OUT, F=UP, H=OUT, P=UP, **LOCK).head(3, 'snap', .22, yaw=-20)
    m.step('L', 1, .22, 0, 14, lift=.03, dur=.35).step('R', 2, .1, 0, 14, lift=.03, dur=.35).step('R', 3, .22, 0, 14, lift=.03, dur=.35).step('L', 4, .12, 0, 14, lift=.03, dur=.35)
    m.hand('B', 0, 'flat').mirrored()


def box(m):
    m.groove(bounce=.014)
    # Two forearms and two hands make one square, and it rolls a side at a time.
    front = dict(U=(.62, -.12, .78))
    m.arm('L', 0, **front, F=IN, H=UP, P=BACK, **LOCK).arm('R', 0, U=(.62, .3, .7), F=IN, H=DOWN, P=BACK, **LOCK)
    m.arm('L', 1, U=(.85, 0, .5), F=UP, H=IN, P=DOWN, **LOCK).arm('R', 1, U=(.62, -.12, .78), F=IN, H=IN, P=UP, **LOCK)
    m.arm('L', 2, U=(.62, .3, .7), F=IN, H=DOWN, P=BACK, **LOCK).arm('R', 2, **front, F=IN, H=UP, P=BACK, **LOCK)
    m.arm('L', 2.5, U=(.85, 0, .5), F=UP, H=OUT, P=UP, **LOCK).arm('R', 2.5, U=(.85, 0, .5), F=UP, H=OUT, P=UP, **LOCK)
    m.arm('L', 3, U=(.85, 0, .5), F=UP, H=IN, P=DOWN, **LOCK).arm('R', 3, U=(.85, 0, .5), F=UP, H=IN, P=DOWN, **LOCK)
    m.chest(0, 'snap', .22, yaw=8).chest(1, 'snap', .22, yaw=0, side=.4).chest(2, 'snap', .22, yaw=-8, side=0).chest(3, 'snap', .22, yaw=0)
    m.head(0, 'snap', .22, yaw=10).head(1, 'snap', .22, yaw=0, roll=6).head(2, 'snap', .22, yaw=-10, roll=0).head(3, 'snap', .22, yaw=0).weight(0, .3).weight(2, -.3)
    m.hand('B', 0, 'flat').mirrored()


def halo(m):
    m.groove(bounce=.016)
    seq = [(dict(U=OUT, F=UP, H=IN, P=DOWN), dict(U=OUT, F=UP, H=OUT, P=UP)), (dict(**OVER, H=(-.4, -.6, .8), P=DOWN), dict(U=OUT, F=UP, H=UP, P=FWD)),
           (dict(U=OUT, F=OUT, H=UP, P=OUT), dict(**OVER, H=IN, P=DOWN)), (dict(U=OUT, F=UP, H=OUT, P=UP), dict(**OVER, H=UP, P=FWD)),
           (dict(U=OUT, F=DOWN, H=OUT, P=DOWN), dict(U=OUT, F=UP, H=IN, P=DOWN)), (dict(U=(.55, 0, .85), F=IN, H=IN, P=DOWN), dict(U=OUT, F=UP, H=OUT, P=UP)),
           (dict(U=(.55, 0, .85), F=UP, H=IN, P=DOWN), dict(U=(.55, 0, .85), F=IN, H=IN, P=DOWN)), (dict(U=OUT, F=UP, H=OUT, P=UP), dict(U=OUT, F=UP, H=OUT, P=UP))]
    for i, (left, right) in enumerate(seq):
        m.arm('L', i / 2, **left, ease='snap', dur=.2).arm('R', i / 2, **right, ease='snap', dur=.2).head(i / 2, 'snap', .2, yaw=(18, -18, -26, 0, 26, 12, 0, 0)[i])
    m.step('L', 2, .24, 0, 16, lift=.03, dur=.4).step('L', 4, .12, 0, 14, lift=.03, dur=.4).bend(2, .1).bend(3.5, .05).hand('B', 0, 'flat').mirrored()


def fingers(m):
    m.groove(bounce=.01)
    spots = [((.06, 1.34, .32), IN, DOWN, 'flat'), ((.06, 1.34, .32), IN, DOWN, 'hook'), ((.12, 1.36, .32), UP, BACK, 'hook'), ((.12, 1.36, .32), UP, BACK, 'flat')]
    other = [((.06, 1.28, .32), IN, UP, 'hook'), ((.06, 1.28, .32), IN, UP, 'flat'), ((.12, 1.42, .32), DOWN, BACK, 'flat'), ((.12, 1.42, .32), DOWN, BACK, 'hook')]
    for i in range(8):
        for s, table in (('L', spots), ('R', other)):
            at, H, P, shape = table[i % 4]
            m.reach(s, i, at, elbow=(1, -.35, .1), H=H, P=P, ease='snap', dur=.25).hand(s, i, shape, 'snap', .2)
    m.head(0, pitch=14).head(2, 'snap', .3, yaw=8, pitch=12).head(4, 'snap', .3, yaw=-8, pitch=12).weight(0, .3).weight(4, -.3).chest(0, pitch=5).chest(4, roll=3).chest(0, roll=-3)


def tower(m):
    m.groove(bounce=.014)
    for i in range(8):
        u = i / 7
        low, high = ('L', 'R') if i % 2 else ('R', 'L')
        height = 1.08 + .8 * u
        m.reach(high, i, (.0, height + .1, .3 - .12 * u), elbow=(1, .1 + .4 * u, .1), H=IN, P=DOWN, ease='snap', dur=.25)
        m.reach(low, i, (.0, height, .3 - .12 * u), elbow=(1, .1 + .4 * u, .1), H=IN, P=UP if i % 4 > 1 else DOWN, ease='snap', dur=.25)
        m.head(i, 'snap', .3, pitch=10 - 26 * u).bend(i, .16 - .13 * u, 'snap', .3).chest(i, 'snap', .3, side=.35 if i % 2 else -.35)
    m.arm('B', 8, U=(.4, -.9, .2), F=(-.2, .1, 1), ease='soft', dur=.6).hand('B', 0, 'flat').heel('B', 6, 14).heel('B', 7, 22).heel('B', 8, 0)


def gate(m):
    m.step('L', 0, .3, 0, 20).step('R', 0, .3, 0, 20).bend(0, .16, 'fall', .3).arm('B', 0, U=OUT, F=OUT, H=UP, P=OUT, ease='snap', dur=.24).chest(0, 'hit', pop=.7).head(0, 'hit', pitch=-6)
    m.arm('B', 1, U=OUT, F=UP, H=OUT, P=UP, **LOCK).chest(1, 'hit', pop=0)
    m.arm('B', 2, **OVER, H=IN, P=DOWN, **LOCK).bend(2, .08, 'hit')
    m.arm('B', 2.5, U=OUT, F=UP, H=IN, P=DOWN, **LOCK).arm('B', 3, U=OUT, F=DOWN, H=OUT, P=DOWN, **LOCK).bend(3, .2, 'hit').head(3, 'snap', pitch=10)
    m.arm('L', 4, U=(.55, 0, .85), F=IN, H=IN, P=DOWN, **LOCK).arm('R', 4, U=(.55, .25, .8), F=IN, H=IN, P=DOWN, **LOCK).bend(4, .1, 'hit').head(4, 'snap', pitch=0)
    m.arm('L', 5, U=OUT, F=UP, H=OUT, P=UP, **LOCK).arm('R', 5, U=(.55, 0, .85), F=IN, H=UP, P=BACK, **LOCK).head(5, 'snap', yaw=26).weight(5, .6).hips(5, 'hit', roll=-6)
    m.arm('R', 6, U=OUT, F=UP, H=OUT, P=UP, **LOCK).arm('L', 6, U=(.55, 0, .85), F=IN, H=UP, P=BACK, **LOCK).head(6, 'snap', yaw=-26).weight(6, -.6).hips(6, 'hit', roll=6)
    m.arm('B', 7, U=(.62, -.12, .78), F=IN, H=IN, P=DOWN, **LOCK).head(7, 'snap', yaw=0, pitch=8).weight(7, 0).hips(7, 'hit', roll=0).bend(8, .16, 'fall', .3).hand('B', 0, 'flat')


def cascade(m):
    m.groove(bounce=.014, rate=2)
    levels = [dict(U=(.6, -.55, .6), F=IN, H=IN, P=DOWN), dict(U=(.62, -.05, .8), F=IN, H=IN, P=DOWN), dict(U=OUT, F=UP, H=IN, P=DOWN), dict(**OVER, H=IN, P=DOWN)]
    for i in range(16):
        up = i % 8
        level = up if up < 4 else 7 - up
        m.arm('L', i / 2, **levels[level], ease='snap', dur=.22).arm('R', i / 2, **levels[3 - level], ease='snap', dur=.22)
        m.head(i / 2, 'snap', .22, pitch=8 - 5 * level, yaw=(8, -8)[i % 2])
    for i, s in enumerate('LRLRLRLR'):
        m.step(s, i + 1, .14, 0, 14, lift=.04, dur=.4, w=.4)
    m.hand('B', 0, 'flat')


def scribe(m):
    m.groove(bounce=.012)
    slow = dict(ease='soft', dur=.9)
    m.arm('L', 0, U=(.55, -.35, .75), F=(-.7, 0, .7), H=(0, .7, .7), P=(.3, .7, -.7), **slow).arm('R', 0, U=(.55, -.6, .5), F=(-.2, .1, 1), H=(0, 0, 1), P=UP, **slow)
    m.arm('L', 2, U=(.85, -.1, .5), F=UP, H=IN, P=DOWN, **slow).arm('R', 2, U=(.6, -.5, .6), F=IN, H=IN, P=UP, **slow).head(2, 'soft', 1, yaw=14, pitch=6)
    m.arm('L', 4, U=OUT, F=(.6, .8, 0), H=OUT, P=UP, **slow).arm('R', 4, U=(.55, -.35, .75), F=(-.7, 0, .7), H=(0, .7, .7), P=(.3, .7, -.7), **slow).head(4, 'soft', 1, yaw=0, pitch=0)
    m.arm('R', 6, U=(.85, -.1, .5), F=UP, H=IN, P=DOWN, **slow).arm('L', 6, U=(.6, -.5, .6), F=IN, H=IN, P=UP, **slow).head(6, 'soft', 1, yaw=-14, pitch=6)
    m.weight(1, .4, 'flow').weight(5, -.4, 'flow').hand('B', 0, 'flat')


moves = [
    dict(id='tut-king', label='King Tut', counts=8, energy=.6, family='arms', roles='groove answer', mirrored=True, dance=king),
    dict(id='tut-box', label='Rolling box', counts=8, energy=.65, family='arms', roles='groove answer drive', mirrored=True, dance=box),
    dict(id='tut-halo', label='Halo angles', counts=8, energy=.8, family='arms', roles='drive answer', mirrored=True, dance=halo),
    dict(id='tut-fingers', label='Finger tuts', counts=8, energy=.35, family='arms', roles='calm groove suspense surge', dance=fingers),
    dict(id='tut-tower', label='Tower', counts=8, energy=.6, family='reach', roles='rise lift', dance=tower),
    dict(id='tut-gate', label='Open gate', counts=8, energy=.95, family='hits', roles='impact drive', dance=gate),
    dict(id='tut-cascade', label='Cascade', counts=8, energy=.85, family='arms', roles='surge lift drive', dance=cascade),
    dict(id='tut-scribe', label='Slow geometry', counts=8, energy=.3, family='flow', roles='calm release', dance=scribe),
    dict(id='tut-temple', label='Temple routine', chain='king box fingers halo cascade tower gate -king', energy=.7, family='arms', roles='groove drive'),
]
