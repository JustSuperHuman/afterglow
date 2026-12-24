type Crops = { head?: string; whole?: string };
const found = new Map<string, Promise<Crops>>();
/**
 * How to frame a dancer's picture, as CSS object-view-box values. The source pictures leave very different
 * margins: `whole` puts the full figure in the middle of a square, and `head` closes in on the face of
 * anyone tall enough to need it. Photos without a cut-out background are left as they are.
 */
export function framing(url: string) {
  let result = found.get(url); if (!result) found.set(url, result = measure(url).catch(() => ({}))); return result;
}
async function measure(url: string): Promise<Crops> {
  const full = await createImageBitmap(await (await fetch(url)).blob()), width = 120, height = Math.round(width * full.height / full.width);
  const context = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })!; context.drawImage(full, 0, 0, width, height); full.close();
  const { data } = context.getImageData(0, 0, width, height), solid = (x: number, y: number) => data[(y * width + x) * 4 + 3] > 40;
  let left = width, right = 0, top = height, bottom = 0;
  for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) if (solid(x, y)) { left = Math.min(left, x); right = Math.max(right, x + 1); top = Math.min(top, y); bottom = Math.max(bottom, y + 1); }
  const wide = right - left, tall = bottom - top;
  if (wide <= 0 || tall <= 0 || wide === width && (tall === height || top > 0)) return {};
  // A square around a point. It may reach past the picture: the empty part simply shows the tile.
  const square = (cx: number, y: number, side: number) => `inset(${[y / height, 1 - (cx + side / 2) / width, 1 - (y + side) / height, (cx - side / 2) / width].map(share => `${(share * 100).toFixed(1)}%`).join(' ')})`;
  const side = Math.max(wide, tall) * 1.14, whole = square((left + right) / 2, (top + bottom) / 2 - side / 2, side);
  if (wide / tall > .85) return { whole, head: whole };
  let sum = 0, count = 0; for (let y = top; y < top + tall * .12; y++) for (let x = left; x < right; x++) if (solid(x, y)) { sum += x; count++; }
  const close = tall * .36; return { whole, head: square(sum / count, top - close * .1, close) };
}
