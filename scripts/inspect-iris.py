import bpy,json
from pathlib import Path
r=Path('F:/JustSomethin');im=bpy.data.images.load(str(r/'assets/reference/franchise-rigs/mario/textures/mario_irisDif.tif'));im.scale(512,512);im.filepath_raw=str(r/'artifacts/rigs/mario-iris.png');im.file_format='PNG';im.save()
