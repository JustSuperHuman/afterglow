Open `model/mrcolor_v3_acc.blend` for the dressed character, or `model/mrcolor_v3.blend` for
the base character. Both have the production DanRig, facial shape keys, tattoos, and muscle
controls on the `Body` object. The dressed model adds the JustGains headband, hair cards,
chain, and pendant.

v3 rests in Dan's A pose (upper arms 29° below horizontal). Its torso, shoulders and upper arms
use Dan's CC4 vertex layout (`../shared/dan-ref/Dan.blend`) under the original sculpt, with the
armpit rebuilt from Dan's edge structure. A second Armature modifier blends dual-quaternion
skinning over the shoulder girdle (vertex group `dqs_mask`), as the dance runtimes do. Its
Body and Arm maps are in `hybrid/tex_v3/`. `model/mrcolor_v2_acc.blend` and
`model/mrcolor_v2.blend` are the untouched v2 originals; the scripts below describe how v2 was
built, and `python scripts/run-color-dan-pipeline.py` at the project root derives v3 from it.

Edit textures in `hybrid/tex/` and artwork in `tattoo/`. The skin maps and reference
rig are in `../shared/`. Keep those shared files available for Ms. Color too.
Earlier standalone model exports are in `archive/models/`.

The copied scripts resolve their old paths through `../shared/workspace_paths.py`.
Run Blender scripts with Blender 5.2 and system scripts with Python. The original
build sequence and material settings are documented in `source-notes.md`.
The derivation scripts kept under Ms. Color's `scripts/archive/` are historical
templates; use her current scripts for further edits.

From the project root, render the current model with:

```powershell
$studioRoot = (Get-Location).Path
& 'C:\Program Files\Blender Foundation\Blender 5.2\blender.exe' -b --python-exit-code 1 `
  -P "$studioRoot\assets\characters\mr-color\scripts\shot.py" -- `
  "$studioRoot\assets\characters\mr-color\model\mrcolor_v3_acc.blend" `
  "$studioRoot\assets\characters\mr-color\review" `
  "$studioRoot\character-review\portrait-shots.json"
```

`review/` contains front, back, and face renders of the dressed v3 model (v3 rests in the A pose).
Finished demos and the model showcase are in `../exports/`.
