Open `model/mscolor.blend`. This is the final second build, formerly
`F:\X-Followers\mscolor\b\model\mscolor.blend`. Its build data now sits directly
in this character folder. Earlier head and eye experiments are in `archive/models/`.

`Body`, `Head`, `Eyes`, and `Lashes` share the production DanRig. The `Body` object
has 21 muscle highlight controls. She shares the reference rig, solver, and skin
maps under `../shared/` with Mr. Color.

Her model uses the solver's reference height. For a shot with both characters,
her `true_height_m` property is 1.575 m; the original build notes specify a rig
scale of `1.575 / 1.805`. Her eyes can turn, but her eyelids and lips do not animate.

Textures are in `hybrid/tex/` and `hybrid/head_tex/`. `scripts/` contains the current
body, head, eye, material, pose, and rendering tools. They default to this final
build through `../shared/workspace_paths.py`; the old `MSCOLOR_ROOT` override is
only needed when working on another build. `source-notes.md` preserves the full
build sequence. The historical derivation templates are in `scripts/archive/`;
they predate the hand edits to the finished character.

Use Mr. Color's `scripts/shot.py` with this model path and this folder's `review/`
as the output directory to regenerate the front, back, and face previews.
Use absolute paths for Blender render outputs. Finished demos, her showcase,
and the duo dance are in `../exports/`.
