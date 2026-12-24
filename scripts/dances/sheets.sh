#!/bin/sh
# Build styles side by side: sheets.sh vogue krump ...
# Set WITH to ask for more than the clips: WITH="sheet strip blend" (contact sheets, card pictures, editable files).
cd "$(dirname "$0")" || exit 1
blender="${BLENDER_PATH:-../../.cache/blender/blender-5.2.3-windows-x64/blender.exe}"
root=$(cd ../.. && (pwd -W 2>/dev/null || pwd))
mkdir -p ../../.cache/dances
for style in "$@"; do
  extra=""
  case " ${WITH-sheet} " in *" sheet "*) extra="$extra --sheet $root/.cache/dances/sheets";; esac
  case " $WITH " in *" strip "*) extra="$extra --strip $root/.cache/dances/strips";; esac
  case " $WITH " in *" blend "*) extra="$extra --blend $root/assets/dances/$style.blend";; esac
  "$blender" -b --factory-startup --python build.py -- --style "$style" $extra > "../../.cache/dances/$style.log" 2>&1 &
done
wait
for style in "$@"; do grep -E "^MOVE|Error|error|File \"|line [0-9]" "../../.cache/dances/$style.log" | cut -c1-330; done
