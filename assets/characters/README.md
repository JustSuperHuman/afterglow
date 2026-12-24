For the current **dance rigs**, use the packed Blender files in
[`artifacts/color-polish/blender/`](../../artifacts/color-polish/blender/).
The [motion comparisons and material close-ups](exports/Color%20review/Review.md)
show the December 14 changes. See [ASSETS.md](../../ASSETS.md) for the build order.

For the original muscle highlight controls, work on Mr. Color in `mr-color/model/mrcolor_v3_acc.blend` and Ms. Color in
`ms-color/model/mscolor.blend`. Mr. Color's base model is
`mr-color/model/mrcolor_v3.blend`; v3 rebuilds his torso and shoulders on Dan's CC4 layout
(see `mr-color/README.md`), and the v2 files beside it are the untouched originals. The current
models have relative texture paths inside this workspace. Each has the DanRig and 21 muscle
highlight controls.

The dance models (`assets/public/models/mr-color.glb`, `ms-color.glb`) are not exported from these working
files directly. The earlier `python scripts/run-color-shoulder-pipeline.py` rebuilds both dancers' shoulders for the dance
runtimes from `mr-color/model/mrcolor_v2_acc.blend` and from Ms. Color's October 15 model in `F:/Color-Models`
(see ASSETS.md, "Color shoulders v4"). The `.blend` files here are only read. Running that older pipeline alone
would lose the later designer edits and joint corrections.

Each character folder contains `model/`, `scripts/`, and its sculpt inputs and
texture maps. `review/` has fresh front, back, and face renders. Earlier model
iterations are in `archive/models/`. Read the character's README before rebuilding.
The original build notes are preserved as `source-notes.md`.

`shared/` contains the production rig and solver, reference head and skin maps,
packed rig textures, brand artwork, and Remotion compositions. Both characters
use these files. `exports/` contains the finished Color videos, including their
duo dance. Future outputs can go there too.
`work/` is the output folder for new temporary video frames. For video rendering,
run `npm ci` once in `shared/remotion/` to install its copied package and lockfile.

Open [Review Characters.cmd](../../Review%20Characters.cmd) at the project root
or run `npm run characters:review` to review the full local collection. Keep marks
are saved under `assets/character-review/`. Deletion permanently removes the
selected model and its dedicated textures and source files. Shared assets used
by the remaining characters are kept. The Deleted tab contains metadata only.

These assets were copied from `F:\X-Followers`; the originals remain there.
`import-manifest.json` records the source, size, and SHA-256 at copy time for each
file. The working scripts and current Blender files were then updated for this
workspace. `relocation-report.json` records the Blender changes. An inherited
missing HDR environment was replaced with a neutral world background.

Large assets stay out of Git, as does the existing optional character collection.
The review display and these instructions are tracked. The original source
backups and intermediate renders remain in `F:\X-Followers`.
