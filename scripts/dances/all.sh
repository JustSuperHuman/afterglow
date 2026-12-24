#!/bin/sh
# Build every style, ten Blenders side by side, and list the numbers worth a second look.
cd "$(dirname "$0")" || exit 1
./sheets.sh vogue waacking krump tutting liquid gliding glitch jumpstyle amapiano contemporary > ../../.cache/dances/report.txt 2>&1
grep -vE '^MOVE' ../../.cache/dances/report.txt
grep -cE '^MOVE' ../../.cache/dances/report.txt
python - <<'P'
import json, re
for line in open('../../.cache/dances/report.txt', encoding='utf8'):
    if not line.startswith('MOVE'): continue
    name, r = line.split()[1], json.loads(line[line.index('{'):])
    slip, near = float(r['slip'].split()[0]), float(r['near'].split()[0])
    flags = [w for w, bad in ((f"slip {r['slip']}", slip > 10), (f"turn {r['turn']} {r['at']}", r['turn'] > 37), (f"hand {r['hand']}", float(r['hand'].split()[0]) > .225), (f"near {r['near']}", near < 1), (f"sink {r['sink']}", r['sink'] < -1), (f"loop {r['loop']}", r['loop'] > .3), (f"path {r['path']}", r['path'] > .37)) if bad]
    if flags: print(f'{name:<20}', ' | '.join(flags))
P
