import { Quaternion, Vector3 } from 'three';

const mobility = [.61, 1.18, 1.03];
const vectors = (count: number) => Array.from({ length: count }, () => new Vector3());
const rotations = () => Array.from({ length: 6 }, () => new Quaternion());

/** The first six rows are index and thumb pivots in a common palm frame.
 * Other rows are measured pad centres and support radii in millimetres.
 * Apply after finger conditioning. The original animation is never modified. */
export function makeFingertipContact(profile?: number[][]) {
  if (!profile?.length) return;
  if (profile.length !== 23 || profile.some((row, i) => row.length !== (i < 6 ? 3 : 7) ||
      !row.every(Number.isFinite) || (i >= 6 && (!Number.isInteger(row[0]) || row[0] < (i < 16 ? 0 : 4) ||
      row[0] > (i < 16 ? 2 : 5) || row.slice(4).some(x => x <= 0)))))
    throw new Error('Invalid fingertip contact profile');
  const anchors = profile.slice(0, 6).map(row => new Vector3().fromArray(row));
  for (let j = 5; j > 0; j--) if (j % 3) anchors[j].sub(anchors[j-1]);
  const pads = profile.slice(6).map(p => ({
    bone: p[0], offset: new Vector3().fromArray(p, 1), radii: new Vector3().fromArray(p, 4),
  }));
  const local = rotations(), world = rotations(), inverse = rotations();
  const pivot = vectors(6), point = vectors(17), gradient = vectors(3);
  const pairNormal = vectors(70), distance = new Float64Array(70);
  const v = new Vector3(), contact = new Vector3(), q = new Quaternion();
  function radius(i: number, axis: Vector3) {
    const pad = pads[i];
    v.copy(axis).applyQuaternion(inverse[pad.bone]).multiply(pad.radii);
    return .23 * pad.radii.x + .77 * v.length();
  }
  return (digits: Vector3[], clearance = .61, start = 0) => {
    for (let j = 0; j < 6; j++) {
      const a = digits[j < 3 ? j + start : j + 9];
      local[j].set(a.x, a.y, a.z, Math.sqrt(Math.max(.0001, 1 - a.lengthSq()))).normalize();
    }
    for (let pass = 0; pass < 4; pass++) {
      for (let j = pass ? 3 : 0; j < 6; j++) {
        pivot[j].copy(anchors[j]);
        world[j].copy(local[j]);
        if (j % 3) {
          pivot[j].applyQuaternion(world[j-1]).add(pivot[j-1]);
          world[j].premultiply(world[j-1]);
        }
        inverse[j].copy(world[j]).invert();
      }
      for (let i = pass ? 10 : 0; i < 17; i++) {
        const pad = pads[i];
        point[i].copy(pad.offset).applyQuaternion(world[pad.bone]).add(pivot[pad.bone]);
      }
      let closest = Infinity;
      for (let t = 10, k = 0; t < 17; t++) for (let i = 0; i < 10; i++, k++) {
        const n = pairNormal[k].subVectors(point[t], point[i]);
        const d = Math.max(.00001, n.length());
        n.multiplyScalar(1 / d);
        distance[k] = d - radius(t, n) - radius(i, n);
        closest = Math.min(closest, distance[k]);
      }
      // Log-sum-exp blends the nearest pair when the contact slides across a knuckle.
      // Upper bound for .47*log(10*7) over the two complete pad sets.
      if (closest > clearance + 2) { if (!pass) return; break; }
      let sum = 0;
      for (const g of gradient) g.set(0, 0, 0);
      for (let t = 10, k = 0; t < 17; t++) {
        contact.set(0, 0, 0);
        for (let i = 0; i < 10; i++, k++) {
          const w = Math.exp((closest - distance[k]) / .47);
          sum += w;
          contact.addScaledVector(pairNormal[k], w);
        }
        for (let j = 3; j <= pads[t].bone; j++)
          gradient[j-3].add(v.subVectors(point[t], pivot[j]).cross(contact));
      }
      const depth = clearance - closest + .47 * Math.log(sum);
      if (depth <= 0) { if (!pass) return; break; }
      let cost = 256;
      for (let j = 0; j < 3; j++) {
        gradient[j].multiplyScalar(1 / sum);
        cost += mobility[j] * gradient[j].lengthSq();
      }
      const gain = depth * depth / ((depth + .36) * cost);
      for (let j = 0; j < 3; j++) {
        const axis = gradient[j].applyQuaternion(inverse[j+3]);
        const d = axis.length();
        if (d > .000001) {
          const angle = .068 * Math.tanh(d * gain * mobility[j] / .068);
          local[j+3].multiply(q.setFromAxisAngle(axis.multiplyScalar(1 / d), angle)).normalize();
        }
      }
    }
    for (let j = 3; j < 6; j++) {
      const r = local[j];
      digits[j+9].set(r.x, r.y, r.z).multiplyScalar(r.w < 0 ? -1 : 1);
    }
  };
}
