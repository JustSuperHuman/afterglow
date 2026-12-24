"""Steady beat grid of a soundtrack by comb-filtering its onset envelope.

    python audiogrid.py VIDEO [VIDEO ...]      -> writes grid.json beside each video
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import librosa

from capture import find_tool


def onset_envelopes(video, rate=22050, hop=128):
    raw = subprocess.run([find_tool('ffmpeg'), '-v', 'error', '-i', str(video), '-vn', '-ac', '1', '-ar', str(rate), '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    audio = np.frombuffer(raw, np.float32)
    spectrum = np.abs(librosa.stft(audio, n_fft=1024, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=rate, n_fft=1024)
    def flux(mask):
        band = np.log1p(40 * spectrum[mask])
        return np.maximum(0, np.diff(band, axis=1, prepend=band[:, :1])).sum(0)
    return audio, flux(freqs < 160), flux(freqs > 0), rate / hop


def comb(envelope, frame_rate, bpm_range, step):
    """Best (score, bpm, offset_seconds) of a steady pulse train against an onset envelope."""
    envelope = envelope / (envelope.std() + 1e-9)
    time = np.arange(len(envelope)) / frame_rate
    best = (-1, 0, 0)
    for bpm in np.arange(bpm_range[0], bpm_range[1] + 1e-9, step):
        period = 60 / bpm
        phase = (time / period) % 1
        bins = np.minimum((phase * 48).astype(int), 47)
        profile = np.bincount(bins, weights=envelope, minlength=48) / np.maximum(1, np.bincount(bins, minlength=48))
        k = int(profile.argmax())
        score = profile[k] - profile.mean()
        if score > best[0]:
            # Parabolic refinement of the phase bin.
            a, b, c = profile[(k - 1) % 48], profile[k], profile[(k + 1) % 48]
            shift = .5 * (a - c) / (a - 2 * b + c) if abs(a - 2 * b + c) > 1e-9 else 0
            best = (score, bpm, ((k + .5 + shift) / 48 % 1) * period)
    return best


def grid(video):
    audio, low, full, frame_rate = onset_envelopes(video)
    tempo = float(np.atleast_1d(librosa.feature.tempo(onset_envelope=full, sr=frame_rate * 128, hop_length=128))[0])
    while tempo > 150: tempo /= 2
    while tempo < 85: tempo *= 2
    out = {}
    for name, envelope in (('low', low), ('full', full)):
        coarse = comb(envelope, frame_rate, (tempo - 6, tempo + 6), .05)
        fine = comb(envelope, frame_rate, (coarse[1] - .08, coarse[1] + .08), .002)
        out[name] = {'score': float(fine[0]), 'bpm': float(fine[1]), 'offset': float(fine[2] - 0 * 512 / 22050)}
    # The kick decides the beat; the full band confirms tempo.
    chosen = out['low'] if out['low']['score'] > .6 * out['full']['score'] else out['full']
    return {'bpm': chosen['bpm'], 'offset': chosen['offset'] % (60 / chosen['bpm']), 'librosa_tempo': tempo, 'low': out['low'], 'full': out['full'], 'duration': len(audio) / 22050}


if __name__ == '__main__':
    for video in sys.argv[1:]:
        result = grid(video)
        Path(video).with_name('grid.json').write_text(json.dumps(result, indent=1))
        print(Path(video).parent.name, json.dumps({k: (round(v, 3) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}) for k, v in result.items()}))
