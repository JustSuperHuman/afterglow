"""Compact pose stream for Afterglow.Checks --color-comparison."""

import numpy as np
from color_finish import WORK

for who in ("mr-color", "ms-color"):
    folder = WORK / "demo" / who
    data = np.load(folder / "motion.npz")
    m = data["mat"].transpose(0, 1, 3, 2)
    centers = data["centers"][:, [0, 2, 1]]
    centers[:, 2] *= -1
    scales = data["scales"].copy()
    # Leave room for a full arm span and for the hands at lockout in the movie.
    # The Cycles review plates keep the tighter crops for joint inspection.
    envelope = np.sin(np.linspace(0, np.pi, 48)) ** 2
    scales[:48] = 1.29 + 0.79 * (1 - (1 - envelope) ** 2)
    centers[:48, 1] -= 0.095 * envelope
    scales[96:144] = 1.28 + 0.23 * envelope
    centers[96:144, 1] += 0.08 + 0.10 * envelope
    centers[96:144, 0] -= 0.087
    for tag in ("before", "after"):
        weights = np.load(folder / (tag + "-weights.npz"))["w"]
        np.column_stack(
            [centers, scales, np.radians(data["angles"]), m.reshape(len(m), -1), weights]
        ).astype("<f4").tofile(folder / (tag + "-poses.bin"))
