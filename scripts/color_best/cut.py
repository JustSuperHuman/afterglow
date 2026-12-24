"""Before and after, side by side, from film.py's frames: cut.py <who> <out.mp4> (two reps of each lift)"""
import subprocess, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
R = Path(__file__).resolve().parents[2]; who, out = sys.argv[1:]; F = R / 'artifacts/color-best/film' / who
font = lambda n, s: ImageFont.truetype(str(R / f'assets/characters/shared/remotion/public/fonts/Inter-{n}.ttf'), s)
NAMES = {'curl': 'Curl', 'squat': 'Squat', 'press': 'Overhead press', 'row': 'Bent-over row', 'lunge': 'Lunge', 'deadlift': 'Deadlift'}
p = subprocess.Popen([str(R / 'native/publish/tools/ffmpeg.exe'), '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', '1448x720', '-r', '24', '-i', '-', '-c:v', 'libx264', '-crf', '17', '-preset', 'slow', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', out], stdin=subprocess.PIPE)
for clip, name in NAMES.items():
    cells = []
    for k in range(60):
        im = Image.new('RGB', (1448, 720), (10, 12, 18))
        for x, t in ((0, 'installed'), (728, 'best7')): im.paste(Image.open(F / t / clip / f'{k:03d}.png').convert('RGB'), (x, 0))
        d = ImageDraw.Draw(im); d.text((32, 622), name, font=font('Bold', 30), fill='white')
        for x, t in ((32, 'Before'), (760, 'After')): d.text((x, 664), t, font=font('Medium', 24), fill='white')
        cells.append(np.asarray(im).tobytes())
    for _ in range(2):
        for c in cells: p.stdin.write(c)
p.stdin.close(); assert p.wait() == 0
