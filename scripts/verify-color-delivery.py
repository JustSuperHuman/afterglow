"""Compare packed Blender meshes, native samples and the final self-contained GLBs."""

import json
from io import BytesIO

import numpy as np
from color_finish import WORK, Actor
from PIL import Image
from scipy.spatial import cKDTree


def check(who):
    before, after = [Actor(WORK / tag / (who + ".glb")) for tag in ("before", "after")]
    a = after
    assert a.joints == before.joints
    assert np.array_equal(a.P, before.P) and np.array_equal(a.F, before.F)
    assert (
        np.isfinite(a.W).all()
        and a.W.min() >= 0
        and np.max(np.abs(a.attr("WEIGHTS_0").sum(1) - 1)) < 1e-5
    )
    assert np.all((a.D >= 0) & (a.D <= 1))
    assert np.array_equal(a.attr("TEXCOORD_0"), before.attr("TEXCOORD_0"))
    assert a.names[: len(before.names)] == before.names
    for key in before.names:
        if not key.startswith(("ArmPose", "Bend")):
            assert np.array_equal(a.morph(key), before.morph(key))
    gl = a.g.gltf
    maps = []
    for image in gl["images"]:
        with Image.open(BytesIO(a.g.view_bytes(image["bufferView"]))) as im:
            maps.append(im.size)
            im.verify()
    assert maps[:12] == [(4096, 4096)] * 12
    count = 0
    for mesh, src in zip(gl["meshes"], before.g.gltf["meshes"], strict=True):
        for p, old in zip(mesh["primitives"], src["primitives"], strict=True):
            attrs = p["attributes"]
            assert np.array_equal(
                a.g.accessor(attrs["POSITION"]), before.g.accessor(old["attributes"]["POSITION"])
            )
            assert np.array_equal(a.g.accessor(p["indices"]), before.g.accessor(old["indices"]))
            if "normalTexture" not in gl["materials"][p["material"]]:
                continue
            n, t = [a.g.accessor(attrs[k]) for k in ("NORMAL", "TANGENT")]
            assert np.all(np.abs(t[:, 3]) == 1) and np.allclose(np.linalg.norm(t[:, :3], axis=1), 1)
            assert np.max(np.abs(np.sum(n * t[:, :3], axis=1))) < 1e-5
            count += 1
    folder = WORK / "demo" / who
    r = np.load(folder / "edit-bind.npy")
    dist, idx = cKDTree(a.P[:, [0, 2, 1]] * np.array([1, -1, 1])).query(r)
    assert dist.max() < 0.000005
    errors = {}
    for i in (0, 25, 73, 121, 169, 217):
        v = np.load(folder / f"edit-{i:03}.npy")
        target = np.load(folder / f"after-{i:03}.npz")["v"][idx]
        mm = np.linalg.norm(v - target, axis=1) * 1e3
        errors[i] = round(float(mm.max()), 5)
    assert max(errors.values()) < 0.15, errors
    a.motions()
    k = len(a.names)
    native = np.fromfile(WORK / "after" / (who + "-samples.bin"), "<f4").reshape(len(a.dance), -1)
    diff = float(np.abs(native[:, -k:] - a.dance_weights).max())
    assert diff < 0.001
    poses = np.load(folder / "motion.npz")["mat"]
    for tag, actor in [("before", before), ("after", after)]:
        stream = np.fromfile(folder / (tag + "-poses.bin"), "<f4").reshape(240, -1)
        s = len(actor.names)
        assert np.array_equal(poses.transpose(0, 1, 3, 2).reshape(240, -1).astype("f"), stream[:, 5:-s])
        assert np.max(np.abs(np.stack([actor.weights(m) for m in poses]) - stream[:, -s:])) < 0.00001
    print(
        "PASS",
        who,
        len(a.joints),
        "joints",
        len(maps),
        "maps",
        count,
        "tangent frames",
        errors,
        flush=True,
    )
    return {
        "joints": len(a.joints),
        "bodyShapes": k,
        "images": maps,
        "poseErrorMm": errors,
        "sampleWeightError": diff,
    }


if __name__ == "__main__":
    report = {who: check(who) for who in ("mr-color", "ms-color")}
    (WORK / "test/delivery.json").write_text(json.dumps(report, indent=2))
