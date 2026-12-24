"""Relax finger creases over a pose library, using a constrained linear skin fit."""

import numpy as np
from color_finish import put, step
from scipy import sparse


def refine_digits(a):
    # The volume mask useful at the wrist can push the two sides of an inside
    # knuckle into one another. Make a gradual transition back to linear skin.
    hand = abs(a.jp[a.joints.index("LeftHand"), 0])
    dist = abs(a.p[:, 0]) - hand
    fade = step((dist - 0.074) / 0.021)
    d = a.D[a.first] * (1 - step((dist - 0.055) / 0.016))
    w = a.W[a.first].copy()
    j = a.J[a.first]
    # Even coverage of motion, including tightly curled and extended hands.
    train = np.r_[np.arange(7, len(a.dance), 26), np.arange(len(a.dance), len(a.samples), 10)]
    poses = a.samples[train]
    for sign in (-1, 1):
        f = (dist > 0.070) & (a.p[:, 0] * sign > 0)
        ok = f[a.edges].all(1) & (a.length > 0.00055) & (a.length < 0.024)
        ids, ed = np.unique(a.edges[ok], return_inverse=True)
        l, r = ed.reshape(-1, 2).T
        rest = a.length[ok]
        p = a.p[ids]
        base = w[ids]
        # Each column maps a transfer from the primary joint into a secondary
        # influence to an exact change in position in all training frames.
        basis = np.zeros((len(ids), len(poses), 3, 4))
        for t, m in enumerate(poses):
            mat = m[j[ids]]
            basis[:, t] = np.einsum("nkij,nj->nik", mat[:, :, :3, :3], p) + mat[:, :, :3, 3].transpose(
                0, 2, 1
            )
        q0 = np.einsum("ntij,nj->nti", basis, base)
        b = (basis[:, :, :, 1:] - basis[:, :, :, :1]).reshape(len(ids), -1, 3)
        b *= base[:, None, 1:] > 0
        bt = b.transpose(0, 2, 1)
        inv = np.linalg.inv(bt @ b + np.eye(3) * len(poses) * 0.006**2) @ bt
        # Convert edge corrections to per-vertex movement, prioritising short edges.
        wt = 1 / np.maximum(rest, 0.0016)
        op = sparse.csr_matrix(
            (np.r_[wt, -wt], (np.r_[l, r], np.tile(np.arange(len(l)), 2))), shape=(len(p), len(l))
        )
        op = sparse.diags(1 / np.maximum(abs(op).sum(1).A1, 1e-9)) @ op
        q = q0
        dw = np.zeros((len(ids), 3))
        for it in range(18):
            diff = q[r] - q[l]
            ratio = np.linalg.norm(diff, axis=2) / rest[:, None]
            clamp = np.clip(ratio, 0.68, 1.34)
            pull = np.clip(1 - clamp / np.maximum(ratio, 0.01), -0.83, 0.75)
            move = op @ (diff * pull[:, :, None]).reshape(len(l), -1)
            change = np.einsum("nij,nj->ni", inv, move)
            dw = 0.952 * dw + 0.84 * change
            # No new joints. Bound the maximum travel even on a fully closed fist.
            dw = np.maximum(dw, -base[:, 1:])
            scale = np.maximum.reduce(
                [
                    np.ones(len(ids)),
                    np.max(abs(dw), axis=1) / 0.068,
                    abs(dw.sum(1)) / 0.085,
                    np.linalg.norm((b @ dw[:, :, None]).reshape(q.shape), axis=2).max(1) / 0.0013,
                ]
            )
            dw *= np.minimum(1, fade[ids] / scale)[:, None]
            q = q0 + (b @ dw[:, :, None]).reshape(q.shape)
        v = np.maximum(0, base + np.column_stack((-dw.sum(1), dw)))
        v /= v.sum(1, keepdims=True)
        order = np.argsort(-v, axis=1, kind="stable")
        j[ids] = np.take_along_axis(j[ids], order, axis=1)
        w[ids] = np.take_along_axis(v, order, axis=1)
        print(a.who, sign, "adjusted", np.sum(np.max(abs(dw), axis=1) > 1.0e-5), "vertices", flush=True)
    for i, pr in enumerate(a.ps):
        welded = a.welded[a.slice(i)]
        if not (dist[welded] > 0.055).any():
            continue
        for k, v in [("JOINTS_0", j), ("WEIGHTS_0", w), ("_DQS", d)]:
            attr = pr["attributes"]
            attr[k] = put(a.g, v[welded], a.g.gltf["accessors"][attr[k]]["componentType"])
