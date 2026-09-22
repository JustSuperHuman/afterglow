# Plots artifacts/drops/*.json from diagnose-drops.mjs. Diagnostic only.
import json, glob, sys
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors = {'intro':'#64667f','groove':'#6b8da8','build':'#c3a5ef','drop':'#94ddc5','break':'#777da4','outro':'#686776','ambient':'#696f78'}
def smooth(v, r=4):
    # Centered, so features are not shifted later in time.
    return [sum(v[max(0, i-r):i+r+1]) / len(v[max(0, i-r):i+r+1]) for i in range(len(v))]
for path in glob.glob('artifacts/drops/*.json'):
    d = json.load(open(path))
    t = [i * d['dt'] for i in range(len(d['energy']))]
    fig, ax = plt.subplots(figsize=(18, 5))
    for s in d['sections']:
        ax.axvspan(s['start'], s['end'], color=colors.get(s['kind'], '#888'), alpha=.25)
        ax.text(s['start'] + .5, 1.42, s['kind'], fontsize=7)
    for b in d.get('builds', []): ax.axvspan(b['start'], b['end'], ymin=.93, ymax=1, color='#c050ff', alpha=.8)
    for v in d.get('vocals', []): ax.axvspan(v['start'], v['end'], ymin=0, ymax=.04, color='#ff9040', alpha=.9)
    ax.plot(t, smooth(d['energy']), lw=.8, label='energy', color='#222')
    ax.plot(t, smooth(d['bass']), lw=.8, label='bass', color='#0a6')
    ax.plot(t, smooth(d['treble']), lw=.6, label='treble', color='#d33', alpha=.6)
    if d.get('vocal'): ax.plot(t, smooth(d['vocal']), lw=.7, label='vocal', color='#f80')
    if d.get('build'): ax.plot(t, d['build'], lw=.8, label='build', color='#90f')
    for c in d['cues']:
        if c['type'] == 'impact': ax.axvline(c['time'], color='r', lw=1.6)
    for c in d.get('candidates', []): ax.plot([c['time']], [c['score']], 'kx', ms=4)
    ax.set_xlim(0, d['duration']); ax.set_ylim(0, 1.5); ax.set_xticks(range(0, int(d['duration']), 10)); ax.tick_params(labelsize=7)
    ax.set_title(f"{d['name']}  {d['bpm']} BPM  analysis {d['ms']:.0f} ms"); ax.legend(loc='upper right', fontsize=7)
    fig.tight_layout(); fig.savefig(path.replace('.json', '.png'), dpi=80); plt.close(fig)
