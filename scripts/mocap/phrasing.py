"""Which beat is count one? Estimated from where the soundtrack changes, and from where the steps change.

    python phrasing.py VIDEO_ID [...]

Dance music changes on the bar line: a new layer, a fill resolving, a drop.
For each beat the spectrum of the four counts before is compared with the four
after; the phase (mod 8) with the strongest average change is count one.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import librosa

from capture import find_tool

ROOT = Path(__file__).resolve().parents[2]


def phrase_phase(video_id):
    video = ROOT / f'assets/reference/dance-videos/{video_id}/video.mp4'
    grid = json.loads(video.with_name('grid.json').read_text())
    meta = json.loads((ROOT / f'assets/reference/motions/beat/{video_id}.json').read_text())
    rate = 22050
    raw = subprocess.run([find_tool('ffmpeg'), '-v', 'error', '-i', str(video), '-vn', '-ac', '1', '-ar', str(rate), '-f', 'f32le', '-'], capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    mel = np.log1p(30 * librosa.feature.melspectrogram(y=audio, sr=rate, n_fft=2048, hop_length=256, n_mels=48))
    frame_time = np.arange(mel.shape[1]) * 256 / rate
    period, offset = 60 / grid['bpm'], grid['low']['offset']
    count = int((len(audio) / rate - offset) / period)
    beats = np.stack([mel[:, (frame_time >= offset + n * period) & (frame_time < offset + (n + 1) * period)].mean(1) for n in range(count)])
    energy = beats.sum(1)
    scores = np.zeros(8)
    hits = np.zeros(8)
    for n in range(8, count - 8):
        for span in (4, 8):
            before, after = beats[n - span:n].mean(0), beats[n:n + span].mean(0)
            change = np.linalg.norm(after - before) / (np.linalg.norm(after) + np.linalg.norm(before) + 1e-9)
            # Audio beat n as a motion beat (the motion grid may sit half a beat away and drift).
            motion = int(round((offset + n * period) * meta['rate'] - meta['shift']))
            scores[motion % 8] += change
            hits[motion % 8] += 1
    scores /= np.maximum(hits, 1)
    order = np.argsort(-scores)
    return {'id': video_id, 'count_one_mod8': int(order[0]), 'contrast': float(scores[order[0]] / scores.mean()), 'runner_up': int(order[1]), 'scores': [round(float(s / scores.mean()), 2) for s in scores]}


def motion_phase(video_id):
    """Count one from the dancing itself: the beat (mod 8) on which the steps change.

    A step repeats every two or four counts. While it lasts, the counts before a
    beat look like the counts after it; where the step changes they do not.
    Demonstrations and routines change step on count one.
    """
    data = np.load(ROOT / f'assets/reference/motions/beat/{video_id}.npz')
    meta = json.loads(str(data['meta']))
    scores, hits = np.zeros(8), np.zeros(8)
    for shot in meta['shots']:
        a, n = shot['frame'], shot['frames']
        quat, beat = data['quat'][a:a + n].astype(float), data['beat'][a:a + n]
        first = int(np.ceil(beat[0] - 1e-6))
        start = int(round((first - beat[0]) * 15))
        counts = (n - start) // 15
        if counts < 16:
            continue
        # One row per count: 15 frames of every joint.
        rows = quat[start:start + counts * 15].reshape(counts, 15, quat.shape[1], 4)
        for b in range(4, counts - 4 + 1):
            change = 0.0
            for lag in (2, 4):
                # Unit quaternions q and -q are the same rotation.
                change += float((1 - np.abs((rows[b - lag:b] * rows[b:b + lag]).sum(-1))).mean())
            scores[(first + b) % 8] += change
            hits[(first + b) % 8] += 1
    scores /= np.maximum(hits, 1)
    order = np.argsort(-scores)
    return {'motion_count_one_mod8': int(order[0]), 'motion_contrast': float(scores[order[0]] / scores.mean()), 'motion_runner_up': int(order[1]),
            'motion_scores': [round(float(v / scores.mean()), 2) for v in scores]}


if __name__ == '__main__':
    for video_id in sys.argv[1:]:
        print(json.dumps({**phrase_phase(video_id), **motion_phase(video_id)}))
