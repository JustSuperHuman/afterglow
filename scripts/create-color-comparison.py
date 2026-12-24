"""Build a review sheet from the native renderer's matching camera captures."""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
PANEL = 700
HEADER = 58
GAP = 20
canvas = Image.new("RGB", (2 * PANEL + 3 * GAP, 2 * (PANEL + HEADER) + 3 * GAP), "#15181e")
draw = ImageDraw.Draw(canvas)
font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 26)
for row, (character, name) in enumerate((("mr-color", "Mr. Color"), ("ms-color", "Ms. Color"))):
    for column, (version, label) in enumerate((("before", "Before"), ("after", "Rebuilt"))):
        source = ROOT / "native/artifacts" / f"color-rig-tripo-{version}" / f"{character}-overhead-1.3-leftarm.png"
        capture = Image.open(source).convert("RGB").resize((PANEL, PANEL), Image.Resampling.LANCZOS)
        x = GAP + column * (PANEL + GAP)
        y = GAP + row * (PANEL + HEADER + GAP)
        draw.text((x + 14, y + 10), f"{name}  |  {label}", font=font, fill="#f2f5fa")
        canvas.paste(capture, (x, y + HEADER))
output = ROOT / "artifacts/color-reconstruction/arm-comparison.png"
canvas.save(output)
print(output)
