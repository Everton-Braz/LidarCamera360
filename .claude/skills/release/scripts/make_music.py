"""Original soundtrack for a release film, synthesized from scratch (no samples, no third-party music).

python make_music.py <out.wav> --duration 55 --full 12.1 --drive 24.1 --lift 43.4 --end 50.6 [--seed 4] [--key 0]
Times in seconds, taken from the storyboard: --full = the beat enters, --drive = the busiest part, --lift = the last
lift, --end = end card. Bars are fitted between 0 and --end; the times they really land on are printed. Change --key
(semitones) and --seed so that two releases do not share a track.
"""
import argparse
import wave

import numpy as np

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('out')
ap.add_argument('--duration', type=float, required=True)
for name in ('full', 'drive', 'lift', 'end'):
    ap.add_argument(f'--{name}', type=float, required=True)
ap.add_argument('--bar', type=float, default=2.4, help='wanted bar length, 2.4 s = 100 BPM')
ap.add_argument('--seed', type=int, default=4)
ap.add_argument('--key', type=int, default=0)
a = ap.parse_args()
if not 0 < a.full < a.drive < a.lift < a.end < a.duration:
    raise SystemExit('need 0 < full < drive < lift < end < duration')
SR, DUR = 48000, a.duration
BARS = max(4, round(a.end / a.bar))
BAR = a.end / BARS
FULL, DRIVE, LIFT = (round(v / BAR) for v in (a.full, a.drive, a.lift))
print(f'{BARS} bars of {BAR:.3f} s:', ', '.join(
    f'{n} {b * BAR:.1f} s' for n, b in (('full', FULL), ('drive', DRIVE), ('lift', LIFT), ('end', BARS))))
BEAT = BAR / 4
N = int(SR * DUR)
rng = np.random.default_rng(a.seed)
CHORDS = [(50, 57, 62, 65, 69), (46, 53, 58, 62, 69), (53, 57, 60, 65, 72), (48, 55, 60, 64, 67)]  # Dm Bb F C
CHORDS = [tuple(m + a.key for m in c) for c in CHORDS]


def hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def add(bus, at, sig, gain=1.0, pan=0.0):
    i = int(at * SR)
    if i >= N:
        return
    sig = sig[:N - i]
    bus[0, i:i + len(sig)] += sig * gain * np.sqrt((1 - pan) / 2)
    bus[1, i:i + len(sig)] += sig * gain * np.sqrt((1 + pan) / 2)


def osc(f, n, partials, roll):
    t = np.arange(n) / SR
    return sum(np.sin(2 * np.pi * f * k * t + k) / k ** roll for k in range(1, partials + 1))


def pad(m, dur):
    n = int((dur + 1.2) * SR)
    s = sum(osc(hz(m) * d, n, 6, 1.7) for d in (0.997, 1.0, 1.003)) / 3
    t = np.arange(n) / SR
    return s * np.minimum(1, t / 0.9) * np.minimum(1, np.maximum(0, (dur + 1.2 - t) / 1.2))


def pluck(m):
    n = int(0.9 * SR)
    t = np.arange(n) / SR
    s = osc(hz(m), n, 3, 1.4) * np.exp(-t * 6) + 0.4 * np.sin(2 * np.pi * hz(m) * 2 * t) * np.exp(-t * 14)
    return s * np.minimum(1, t / 0.004)


def bass(m, dur):
    n = int(dur * SR)
    t = np.arange(n) / SR
    return np.tanh(1.4 * osc(hz(m), n, 4, 1.6)) * np.minimum(1, t / 0.01) * np.minimum(1, (dur - t) / 0.06)


def kick():
    t = np.arange(int(0.32 * SR)) / SR
    return np.sin(2 * np.pi * (46 * t + 70 / 28 * (1 - np.exp(-28 * t)))) * np.exp(-t * 11) * np.minimum(1, t / 0.002)


def noise(dur, decay):
    n = int(dur * SR)
    x = np.diff(rng.standard_normal(n + 1))
    return x * np.exp(-np.arange(n) / SR * decay)


mel, low, drums = (np.zeros((2, N)) for _ in range(3))
duck = np.ones(N)
K = kick()
for bar in range(BARS):
    t0, ch = bar * BAR, CHORDS[bar % 4]
    for j, m in enumerate(ch):
        add(mel, t0, pad(m, BAR), 0.055, (j - 2) * 0.3)
    if bar >= 1:
        lvl = 0.06 if bar < FULL else 0.085
        notes = [m + 12 for m in ch[1:]]
        for k in range(16 if bar >= FULL else 8):
            step = BAR / (16 if bar >= FULL else 8)
            m = notes[(k * 3 + bar) % 4]
            for e in range(3):  # ping-pong echo
                add(mel, t0 + k * step + e * BEAT * 0.75, pluck(m), lvl * 0.42 ** e, 0.45 * (-1) ** (k + e))
    if bar >= 2:
        root = ch[0] - 12
        for k in ([0, 1.5, 2, 3.5] if bar >= FULL else [0, 2]):
            add(low, t0 + k * BEAT, bass(root, BEAT * (0.95 if bar >= FULL else 1.8)), 0.14)
    quiet = bar == LIFT - 1  # breath before the last part
    if bar >= FULL and not quiet:
        for k in range(4):
            at = t0 + k * BEAT
            add(drums, at, K, 0.42)
            i = int(at * SR)
            seg = duck[i:i + int(0.28 * SR)]
            seg *= 1 - 0.35 * np.exp(-np.arange(len(seg)) / SR * 12)
            add(drums, at + BEAT / 2, noise(0.08, 60), 0.035, 0.2)
            if bar >= DRIVE:
                add(drums, at + BEAT / 4, noise(0.04, 110), 0.014, -0.3)
                add(drums, at + BEAT * 0.75, noise(0.04, 110), 0.014, -0.3)
            if bar >= DRIVE and k in (1, 3):
                add(drums, at, noise(0.22, 22), 0.06)
for at in (FULL * BAR, LIFT * BAR):  # rise into each lift
    n = int(BAR * SR)
    rise = np.convolve(rng.standard_normal(n), np.ones(6) / 6, 'same') * np.linspace(0, 1, n) ** 3
    add(drums, max(0.0, at - BAR), rise, 0.07)
for j, m in enumerate((38, 50, 57, 62, 65, 69, 74)):  # end card chord
    add(mel, a.end, pad(m + a.key, 4.0), 0.08, (j - 3) * 0.2)
add(drums, a.end, K, 0.45)

mix = (mel + low) * duck + drums
wet = np.zeros_like(mix)
ir_n = int(2.0 * SR)
size = 1 << int(np.ceil(np.log2(N + ir_n)))
for c in range(2):
    ir = rng.standard_normal(ir_n) * np.exp(-np.arange(ir_n) / SR * 3.2)
    ir = np.convolve(ir, np.ones(8) / 8, 'same')
    ir /= np.sqrt(np.sum(ir ** 2))
    wet[c] = np.fft.irfft(np.fft.rfft(mel[c], size) * np.fft.rfft(ir, size), size)[:N]
mix += 0.28 * wet
t = np.arange(N) / SR
mix *= np.minimum(1, t / 1.5) * np.clip((DUR - t) / 2.5, 0, 1)
mix = np.tanh(mix / np.abs(mix).max() * 1.5)
mix *= 0.85 / np.abs(mix).max()
with wave.open(a.out, 'wb') as w:
    w.setnchannels(2)
    w.setsampwidth(2)
    w.setframerate(SR)
    w.writeframes((mix.T * 32767).astype('<i2').tobytes())
