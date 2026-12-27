"""Score split_by_reference.py on a synthetic pad and lead with known answers."""
import argparse

import numpy as np

from split_by_reference import add_args, split

SR, BPM = 44100, 127.0
CHORDS = [(62, 65, 67), (62, 65, 70), (60, 65, 67), (60, 64, 67)]
PHRASE = [(0, 1.5, 64), (1.5, 5.5, 65), (7, 1, 67), (8, 1.5, 64), (9.5, 4, 65),
          (13.5, 1.5, 67), (15, .5, 69), (15.5, .5, 67)]
# Higher and busier, with real notes an octave above chord notes.
PHRASE_HIGH = [(0, 1, 74), (1, 1, 77), (2, 2, 72), (4, 1, 69), (5, 3, 74),
               (8, 1.5, 76), (9.5, 1.5, 72), (11, 1, 74), (12, 4, 67)]


def tone(p, dur, rng, voices, detune, attack, release):
    n = int((dur * 60 / BPM + release) * SR)
    t, out = np.arange(n) / SR, np.zeros((n, 2))
    for v in range(voices):
        f = 440 * 2 ** ((p - 69 + detune * rng.uniform(-1, 1)) / 12)
        ph, pan = rng.uniform(0, 2 * np.pi), rng.uniform(.2, .8) if voices > 1 else .5
        s = sum(np.sin(2 * np.pi * f * h * t + h * ph) / h for h in range(1, 13))
        out += s[:, None] * [np.sqrt(1 - pan), np.sqrt(pan)]
    gate = dur * 60 / BPM
    env = np.minimum(1, t / attack) * np.where(t < gate, 1, np.exp(-(t - gate) / (release / 5)))
    return out * env[:, None] / voices


def sdr(ref, est):
    return 10 * np.log10((ref ** 2).sum() / ((ref - est) ** 2).sum())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    add_args(ap)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--high", action="store_true", help="use the higher, busier melody")
    args = ap.parse_args()
    phrase = PHRASE_HIGH if args.high else PHRASE
    rng, n = np.random.default_rng(args.seed), int(128 * 60 / BPM * SR)
    pad, lead, truth = np.zeros((n + SR * 4, 2)), np.zeros((n + SR * 4, 2)), []

    def put(buf, beat, y, g):
        i = int(beat * 60 / BPM * SR)
        buf[i:i + len(y)] += g * y

    for c in range(4):
        for s, ch in enumerate(CHORDS):
            for p in ch:
                put(pad, c * 32 + s * 8, tone(p, 8, rng, 5, .12, .05, .4), .05)
    for start in range(32, 128, 16):
        for b, d, p in phrase:
            put(lead, start + b, tone(p, d, rng, 2, .05, .01, .2), .12)
            truth.append((start + b, p))
    pad, lead = pad[:n], lead[:n]
    c, l, _, _, melody, per_slot = split(pad + lead, SR, args)
    k = slice(int(32 * 60 / BPM * SR), n)        # score only where both parts play
    mix = pad + lead
    print(f"seed {args.seed}, {'high' if args.high else 'low'} melody")
    print("chords found:", "all correct" if [tuple(x) for x in per_slot] == CHORDS else per_slot)
    hit = sum(any(p == q and abs(b - s) < .25 for s, _, q in melody) for b, p in truth)
    print(f"melody notes: {hit}/{len(truth)} found, {len(melody) - hit} extra")
    print(f"chords SDR: {sdr(pad[k], c[k]):.1f} dB (unprocessed mix {sdr(pad[k], mix[k]):.1f})")
    print(f"melody SDR: {sdr(lead[k], l[k]):.1f} dB (unprocessed mix {sdr(lead[k], mix[k]):.1f})")
