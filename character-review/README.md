Run `npm run characters:review` from the project root, or double-click
`Review Characters.cmd`. The display opens at `http://127.0.0.1:4318` and reads
the installed GLBs and the two Color characters.

Click a preview to inspect the character. GLBs can rotate and zoom in 3D.
The Color characters have fresh front, back, and face renders and an Open in
Blender button. Press Keep to check off a character you want to work with.
Use the corner checkboxes to select several characters, then Mark as keepers
or Delete selected. The deletion dialog lists the selected names before files
are deleted. It permanently removes the model, its dedicated source files and
textures, and loose copies in build outputs. Shared assets used by the remaining
characters are preserved. The Deleted tab records the names and cleared space.

Keep marks and deletion records are local under `assets/character-review/`.
Deletion records contain metadata only. There is no restore function.

The current portable application is `native/publish/Afterglow.exe`. The older
September 20 application builds and ZIP package were removed during the review
cleanup. `scripts/cleanup-character-workspace.mjs` previews any remaining legacy
removals; `--execute` applies the plan and `--older-builds` includes the named old
application snapshots. The cleanup report is in `artifacts/character-cleanup-report.json`.
