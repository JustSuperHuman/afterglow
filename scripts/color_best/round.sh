#!/bin/bash
# round.sh <who> <tag> <shots> <compare tags...>: build output -> poses -> renders -> sheet
cd /f/JustSomethin; w=$1; t=$2; s=$3; shift 3
PY=.cache/mocap/venv/Scripts/python.exe; BL=.cache/blender/blender-5.2.3-windows-x64/blender.exe
$PY scripts/color_best/lineup.py prepare $w $t && $BL -b --factory-startup --python-exit-code 1 --python scripts/color_best/lineup.py -- render $w $t $s ${PX:-640} > artifacts/color-best/r-$w-$t.log 2>&1 || { grep -i -B2 -A8 Traceback artifacts/color-best/r-$w-$t.log; exit 1; }
$PY scripts/color_best/lineup.py sheet $w artifacts/color-best/sheets/$w-$t.jpg $s "$@" $t
