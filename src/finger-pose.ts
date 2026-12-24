import { MathUtils, Vector3 } from 'three';

const extension = [.262, .086, .098];
const roll = [.17, .095, .045], width = [-1.6, -.45, .48, 1.9];
const adjacent = [1, 0, 2, 1, 0, 2, 1, 0, 2, 1];

function softLimit(value: number, cap: number) {
  const w = Math.min(.066, cap * .25);
  const t = Math.max(value - cap + w, 0);
  return Math.min(value, cap - w) + w * t / (w + t);
}

/** Condition noisy mocap in the palm's reference frame. Keep authored local animation intact. */
export function makeGripFilter(opposition: number[][], caps = [.673, .751, .537]) {
  if (opposition.length !== 17 || opposition.some(row => row.length !== 9))
    throw new Error('Invalid thumb opposition matrix');
  const drivers = new Float64Array(17);
  const splay = new Float64Array(4);
  return (input: Vector3[]) => {
    let average = 0;
    for (let i = 0; i < 12; i++) average -= input[i].z / 12;
    for (let i = 0; i < 3; i++) drivers[9 + i] = Math.max(-input[i].z, 0);
    const t = MathUtils.clamp((.62 * drivers[9] + .38 * drivers[10]) / .66, 0, 1);
    const grip = t * t * (3 - 2 * t);
    for (let i = 0; i < 9; i++) drivers[i] = input[12 + Math.floor(i / 3)].getComponent(i % 3) * (1 - grip * .84);
    drivers[12] = average;
    drivers[13] = average * average;
    drivers[14] = grip;
    drivers[15] = grip * MathUtils.clamp(average, 0, .72);
    drivers[16] = Math.max(drivers[10] - .5, 0);
    for (let i = 0; i < 9; i++) {
      let v = 0;
      for (let j = 0; j < drivers.length; j++) v += drivers[j] * opposition[j][i];
      input[12 + Math.floor(i / 3)].setComponent(i % 3, v);
    }
    for (let i = 0; i < 12; i++) {
      const q = input[i], level = i % 3;
      if (level === 1 && caps.length >= 5 && q.z <= 0)
        q.z = -Math.hypot(q.z, .9984 * q.y * MathUtils.clamp(-q.z / .14, 0, 1));
      q.z = q.z > 0 ? softLimit(q.z, extension[level]) : -softLimit(-q.z, caps[level]);
      q.x *= roll[level];
      if (level === 0) {
        let z = q.z;
        if (caps.length >= 5 && input[i+1].z < 0) {
          const p = input[i+1], s = p.y * .9984 * MathUtils.clamp(-p.z / .14, 0, 1);
          const extra = Math.max(softLimit(Math.hypot(p.z,s),caps[1]) - .695, 0);
          z += Math.min(Math.max(-z * .52, 0), extra * caps[3]);
        }
        const flex = MathUtils.clamp(-z * 1.4, 0, 1);
        splay[i / 3] = .73 * q.y * (1 - .92 * flex);
        q.y = .0075 * width[i / 3] * flex;
        q.x -= .006 * width[i / 3] * flex;
      } else q.y *= .055;
    }
    if (caps.length >= 5) for (let i = 0; i < 12; i += 3) {
      const extra = Math.max(-input[i+1].z - .695, 0);
      for (let k = 0; k <= 2; k += 2) {
        const q = input[i+k];
        q.z += Math.min(Math.max(-q.z * .52, 0), extra * caps[3 + k/2]);
      }
    }
    for (const i of adjacent) {
      const shift = Math.max(splay[i] - splay[i + 1], 0) * .5;
      splay[i] -= shift;
      splay[i + 1] += shift;
    }
    for (let i = 0; i < 4; i++) input[i * 3].y += splay[i];
  };
}

/** Secondary travel for imported finger tracking, after opposition contact.
 * Applied to the local quaternion vector in the mirrored palm frame. */
export function makeFingerTravel(settings?: number[]) {
  if (!settings) return;
  if ((settings.length !== 13 && (settings.length !== 14 || settings[13] !== 1)) || !settings.every(Number.isFinite) ||
      settings.some(x=>x<0) || !settings[1] || !settings[5] || !settings[10])
    throw new Error('Invalid finger travel calibration');
  const [lateral,band,index,pinky,hinge,cap,tip,base,ring,,limit,,little] = settings;
  const value = new Float64Array(12);
  const maxCurl = [index,227,226,pinky];
  const excess = (d: number, spread: number) => d<=0 ? 0 : d-spread*Math.tanh(d/spread);
  return (digits: Vector3[]) => {
    const tilt=.5*(digits[3].y+digits[6].y);
    const move=limit*Math.tanh(Math.sign(tilt)*excess(Math.abs(tilt)-lateral,band)/limit);
    for (let j=0;j<12;j++)
      value[j]=-2*MathUtils.RAD2DEG*Math.asin(MathUtils.clamp(digits[j].z,-.999,.999));
    const spread=.5*(value[3]+value[9])-value[6];
    const coupled=ring*excess(Math.abs(spread)-14,18)*Math.sign(spread);
    for (let i=0;i<4;i++) {
      const j=i*3;
      digits[j].y-=move;
      const h=value[j+1],t=value[j+2];
      const soft=7.4*Math.tanh(excess(h-hinge,cap)/7.4);
      value[j+1]-=i===3 ? soft+little*excess(h-86,10) : soft*.45;
      const curl=value[j]+value[j+1]+t+.35*(h-90)+.13*(t-45);
      const release=excess(curl-maxCurl[i],7.8)*MathUtils.smoothstep(value[j]-.1*h,9,31);
      value[j]-=base*release;
      value[j+2]-=tip*release;
    }
    value[6]+=coupled; value[3]-=.28*coupled; value[9]-=.15*coupled;
    for (let i=0;i<12;i++) digits[i].z=-Math.sin(.5*MathUtils.DEG2RAD*value[i]);
  };
}
