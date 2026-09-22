"""Decode the user's original DDS color textures for portable glTF materials."""
from pathlib import Path
from PIL import Image
import io,struct
root=Path(__file__).resolve().parent.parent
out=root/'assets/reference/leon-blender/portable-textures';out.mkdir(exist_ok=True)
for path in (root/'assets/reference/leon-blender/textures').glob('*.dds'):
 if not any(s in path.stem for s in ['ALBD','ALBS','_ALB']):continue
 data=bytearray(path.read_bytes())
 if data[84:88]==b'DX10':
  format=struct.unpack_from('<I',data,128)[0]
  # Same BC blocks, same channel values. Pillow supports the UNORM aliases;
  # Blender marks the resulting base-color PNG as sRGB on import.
  if format in [72,75,78,99]:struct.pack_into('<I',data,128,format-1)
 image=Image.open(io.BytesIO(data)).convert('RGBA');image.thumbnail((4096,4096),Image.Resampling.LANCZOS)
 image.save(out/(path.stem+'.png'))
 print(path.stem,image.size)
