// The captured dance library, packed: 16-bit keyframes stored as steps from the key before.
// Written by scripts/pack-dances.mjs, read by the stage. Layout: header length (uint32),
// header (JSON, padded to 4 bytes), then every track's steps (int16), one track after another.
const FULL = 32767;

/**
 * @typedef {{ key: string, name: string, world: number[], parent: number[], position: number[], rotation: number[] }} PackedBone
 * @typedef {{ name: string, times: Float32Array, values: Float32Array }} PackedTrack
 * @typedef {{ id: string, name: string, duration: number, rig: number, tracks: PackedTrack[] }} PackedDance
 */

/** @param {{ rigs: PackedBone[][], dances: PackedDance[] }} library */
export function pack({ rigs, dances }) {
  const clocks = [], known = new Map(), chunks = [];
  const clock = times => {
    const step = times[1] - times[0], even = times[0] === 0 && times.every((t, i) => Math.abs(t - i * step) < 2e-5);
    const entry = even ? { count: times.length, step: (times.at(-1) ?? 0) / Math.max(1, times.length - 1) } : Array.from(times, t => +t.toFixed(5)), key = JSON.stringify(entry);
    if (!known.has(key)) { known.set(key, clocks.length); clocks.push(entry); }
    return known.get(key);
  };
  const listed = dances.map(({ tracks, ...dance }) => ({ ...dance, tracks: tracks.map(({ name, times, values }) => {
    const size = values.length / times.length, scale = size === 4 ? 1 : +(values.reduce((top, v) => Math.max(top, Math.abs(v)), 1e-6)).toPrecision(9), steps = new Int16Array(values.length), last = [0, 0, 0, 0];
    for (let i = 0; i < values.length; i += size) {
      // The same turn either way round; staying in one hemisphere keeps the steps small.
      let sign = 1; if (size === 4) { let dot = 0; for (let k = 0; k < 4; k++) dot += values[i + k] * last[k]; if (dot < 0) sign = -1; }
      for (let k = 0; k < size; k++) { const value = Math.round(values[i + k] * sign / scale * FULL); steps[i + k] = value - last[k]; last[k] = value; }
    }
    chunks.push(steps);
    return size === 4 ? [name, clock(times)] : [name, clock(times), scale];
  }) }));
  let header = new TextEncoder().encode(JSON.stringify({ rigs, clocks, dances: listed }));
  header = Uint8Array.from({ length: Math.ceil(header.length / 4) * 4 }, (_, i) => header[i] ?? 32);
  const out = new Uint8Array(4 + header.length + chunks.reduce((sum, c) => sum + c.byteLength, 0));
  new DataView(out.buffer).setUint32(0, header.length, true); out.set(header, 4);
  let at = 4 + header.length; for (const c of chunks) { out.set(new Uint8Array(c.buffer), at); at += c.byteLength; }
  return out;
}

/** @param {ArrayBuffer} buffer @returns {{ rigs: PackedBone[][], dances: PackedDance[] }} */
export function unpack(buffer) {
  const length = new DataView(buffer).getUint32(0, true), { rigs, clocks, dances } = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
  const steps = new Int16Array(buffer, 4 + length), times = clocks.map(c => Array.isArray(c) ? Float32Array.from(c) : Float32Array.from({ length: c.count }, (_, i) => i * c.step));
  let at = 0;
  return { rigs, dances: dances.map(({ tracks, ...dance }) => ({ ...dance, tracks: tracks.map(([name, clock, scale]) => {
    const size = scale === undefined ? 4 : 3, values = new Float32Array(times[clock].length * size), unit = (scale ?? 1) / FULL;
    let a = 0, b = 0, c = 0, d = 0;
    for (let i = 0; i < values.length; i += size) {
      // A step wider than 16 bits wrapped around on the way in, and wraps back here.
      a = a + steps[at++] << 16 >> 16; b = b + steps[at++] << 16 >> 16; c = c + steps[at++] << 16 >> 16; values[i] = a * unit; values[i + 1] = b * unit; values[i + 2] = c * unit;
      if (size === 4) { d = d + steps[at++] << 16 >> 16; values[i + 3] = d * unit; }
    }
    return { name, times: times[clock], values };
  }) })) };
}
