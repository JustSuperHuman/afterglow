"""Contact sheet of the stage close-ups written by review-color-shoulders-web.mjs.

    python scripts/sheet-color-shoulders-web.py <character> <label> [--cols 4] [--width 640] [--crop x0,y0,x1,y1 in 0..1]
"""
import argparse, re
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument('character'); ap.add_argument('label'); ap.add_argument('--cols', type=int, default=4)
ap.add_argument('--width', type=int, default=640); ap.add_argument('--crop'); ap.add_argument('--views')
a = ap.parse_args()
folder = ROOT / 'artifacts/color-shoulders' / a.character / 'web'
files = sorted(folder.glob(f'{a.label}-*.png'), key=lambda f: (float(re.search(r'-(\d+(?:_\d+)?)-', f.name).group(1).replace('_', '.')), f.name))
if a.views: files = [f for f in files if f.stem.rsplit('-', 1)[1] in a.views.split(',')]
try: font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 16)
except Exception: font = ImageFont.load_default()
tiles = []
for f in files:
    im = Image.open(f).convert('RGB')
    if a.crop:
        x0, y0, x1, y1 = (float(v) for v in a.crop.split(',')); im = im.crop((int(x0 * im.width), int(y0 * im.height), int(x1 * im.width), int(y1 * im.height)))
    tiles.append((f.stem, im.resize((a.width, round(a.width * im.height / im.width)), Image.LANCZOS)))
h = tiles[0][1].height + 22; rows = -(-len(tiles) // a.cols)
sheet = Image.new('RGB', (a.cols * a.width, rows * h), (18, 20, 24)); d = ImageDraw.Draw(sheet)
for i, (name, im) in enumerate(tiles):
    x, y = (i % a.cols) * a.width, (i // a.cols) * h; sheet.paste(im, (x, y + 22)); d.text((x + 6, y + 2), name, fill=(230, 230, 230), font=font)
out = folder / f'{a.label}-sheet.jpg'; sheet.save(out, quality=90); print('SHEET', out)
