"""Phase 0b experiment: split an `other` stem into chords and melody.

Idea: in loop-based music the chord part often plays alone for one pass of the
progression (an intro or breakdown). That pass is a reference for how loud the
chords are at each frequency. Wherever the progression repeats, energy up to
that level is chords, and energy above it is melody.

Needs a constant tempo and a progression that repeats on a fixed cycle. The
user says which cycle is chords only; finding it automatically is future work.
"""
import argparse
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import istft, stft

N_FFT, HOP = 8192, 1024
SPLIT_HZ = 230.0           # below this is bass bleed: goes to `rest`
CHORD_RANGE = (55, 72)     # MIDI pitches searched for chord notes [lo, hi)
MELODY_RANGE = (60, 80)    # MIDI pitches searched for the melody [lo, hi)
NAMES = "C C# D D# E F F# G G# A A# B".split()


def name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"


def pitch_power(power, freqs, pitches):
    """Strongest bin within 0.4 semitone of each pitch. (bins, t) -> (pitches, t)"""
    out = []
    for p in pitches:
        c = 440 * 2 ** ((p - 69) / 12)
        k = np.abs(12 * np.log2(np.maximum(freqs, 1) / c)) <= 0.4
        out.append(power[k].max(0))
    return np.array(out)


def build_reference(power, beats, args):
    """Chord-only power for every frame, taken from the same beat of the reference cycle."""
    cyc, slot = args.cycle, args.slot
    ref_t = args.ref * cyc + np.mod(beats, cyc)
    idx = np.clip(np.searchsorted(beats, ref_t), 0, len(beats) - 1)
    # Smooth in time: the pad's phase and beating differ between passes.
    smooth = uniform_filter1d(power, args.smooth, axis=-1)
    # Cap by the chord's own typical level, so one-off hits in the reference
    # (impacts, risers) are not mistaken for chords.
    ref = np.empty_like(power)
    for s in range(int(cyc // slot)):
        a = args.ref * cyc + s * slot + args.offset
        inside = (beats >= a + 0.4) & (beats < a + slot - 0.2)
        cap = 4 * np.median(power[..., inside], axis=-1, keepdims=True)
        here = (np.mod(beats - args.offset, cyc) // slot) == s
        ref[..., here] = np.minimum(smooth[..., idx[here]], cap)
    return ref


def find_chords(pp, beats, args):
    """Chord notes per slot: strong in the reference and still present in every repeat."""
    lo, hi = CHORD_RANGE
    notes, n_cyc = [], int(np.ceil(beats[-1] / args.cycle - 0.01))
    for s in range(int(args.cycle // args.slot)):
        lev = []
        for c in range(n_cyc):
            a = c * args.cycle + s * args.slot + args.offset
            k = (beats >= a + 0.4) & (beats < a + args.slot - 0.2)
            # The last cycle can stop early: NaN marks slots with no audio.
            lev.append(10 * np.log10(np.median(pp[:, k], axis=1) + 1e-14) if k.any()
                       else np.full(len(pp), np.nan))
        lev = np.array(lev)                      # (cycles, pitches from lo-1 to hi)
        r = lev[args.ref]
        found = [i for i in range(1, hi - lo + 1)
                 if r[i] > r[i - 1] and r[i] > r[i + 1] and r[i] > r[1:-1].max() - 8
                 and np.nanmin(lev[:, i]) > r[i] - 8]
        notes.append([lo - 1 + i for i in found])
    return [(c * args.cycle + s * args.slot + args.offset,
             min((c * args.cycle + (s + 1) * args.slot + args.offset), args.beats), p)
            for c in range(n_cyc) for s, ps in enumerate(notes) for p in ps
            if c * args.cycle + s * args.slot + args.offset < args.beats - 0.1], notes


def find_melody(pp, ref_pp, beats, args):
    """Single-note line through what is left after removing the chord level (Viterbi)."""
    n = MELODY_RANGE[1] - MELODY_RANGE[0]
    excess = np.maximum(pp - 2 * ref_pp, 0)
    # Octave rule: if the pitch an octave down is also present (within 15 dB),
    # this is its overtone, so credit the energy to the lower pitch instead.
    # Compare over about 0.6 beat, because detuned voices make single harmonics fade.
    slow = uniform_filter1d(excess, 13, axis=-1)
    sal = excess[:n].copy()
    for i in range(len(pp) - 1, 11, -1):
        over = slow[i - 12] > slow[i] * 10 ** -1.5
        if i - 12 < n:
            sal[i - 12] += np.where(over, excess[i], 0)
        if i < n:
            sal[i] = np.where(over, 0, sal[i])
    floor = np.median(ref_pp[:n].max(0)) * args.gate
    level = np.vstack([np.log(sal + floor * 1e-2), np.full(len(beats), np.log(floor))])
    # Compressed, so a new note can win while a louder old one is still ringing.
    obs = 0.3 * (level - level.max(0))
    # Starting a note is cheap where its level is rising and expensive where it is not.
    rise = np.zeros_like(level)
    rise[:, 3:-3] = level[:, 6:] - level[:, :-6]
    enter = 5.0 - 1.5 * np.clip(rise, 0, 3)
    enter[n] = 3.0                               # going silent needs no onset
    score, back = obs[:, 0].copy(), np.zeros(obs.shape, int)
    for t in range(1, obs.shape[1]):
        b = int(score.argmax())
        new = score[b] - enter[:, t]
        back[:, t] = np.where(score >= new, np.arange(n + 1), b)
        score = np.maximum(score, new) + obs[:, t]
    path = np.empty(obs.shape[1], int)
    path[-1] = score.argmax()
    for t in range(obs.shape[1] - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    out, start = [], 0
    for t in range(1, len(path) + 1):
        if t == len(path) or path[t] != path[start]:
            end = beats[min(t, len(path) - 1)]
            if path[start] < n and end - beats[start] >= 0.2:
                out.append((beats[start], min(end, args.beats), MELODY_RANGE[0] + path[start]))
            start = t
    return out


def write_midi(path, notes, bpm):
    mid = mido.MidiFile(ticks_per_beat=960)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    ev = [(round(s * 960), 1, p) for s, _, p in notes] + [(round(e * 960), 0, p) for _, e, p in notes]
    now = 0
    for t, on, p in sorted(ev):                  # note-offs sort before note-ons
        tr.append(mido.Message("note_on" if on else "note_off", note=int(p),
                               velocity=90 if on else 0, time=t - now))
        now = t
    mid.save(path)


def split(x, sr, args):
    """x: (samples, channels) -> chords, melody, rest (same shape), plus notes."""
    f, t, X = stft(x.T, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)   # (ch, bins, frames)
    beats = t * args.bpm / 60
    args.beats = len(x) / sr * args.bpm / 60
    power = np.abs(X) ** 2
    ref = build_reference(power, beats, args)

    mono, ref_mono = power.sum(0), ref.sum(0)
    chords, per_slot = find_chords(
        pitch_power(mono, f, range(CHORD_RANGE[0] - 1, CHORD_RANGE[1] + 1)), beats, args)
    mel_p = range(MELODY_RANGE[0], MELODY_RANGE[1] + 12)
    melody = find_melody(pitch_power(mono, f, mel_p), pitch_power(ref_mono, f, mel_p), beats, args)

    # The reference pass is chords by definition, in the notes as in the audio.
    lo, hi_b = args.ref * args.cycle, (args.ref + 1) * args.cycle - 0.3
    melody = [m for m in melody if not lo <= m[0] < hi_b]

    # Share of each bin that the chord level explains; the rest is melody.
    m = np.clip(ref / (uniform_filter1d(power, 3, axis=-1) + 1e-14), 0, 1)
    m = np.where(m > 0.5, 1.0, m)                # within 3 dB of the reference: chords
    m = median_filter(m, size=(1, 1, 5))
    in_ref = (beats >= args.ref * args.cycle) & (beats < (args.ref + 1) * args.cycle + args.offset)
    m[..., in_ref] = 1.0                         # the reference pass is chords by definition
    hi = (f >= SPLIT_HZ)[None, :, None]
    inv = lambda Y: istft(Y, sr, nperseg=N_FFT, noverlap=N_FFT - HOP)[1].T[:len(x)]
    c, l = inv(X * m * hi), inv(X * (1 - m) * hi)
    return c, l, x[:len(c)] - c - l, chords, melody, per_slot


def add_args(ap):
    ap.add_argument("--bpm", type=float, default=127.0)
    ap.add_argument("--cycle", type=float, default=32, help="length of the progression in beats")
    ap.add_argument("--slot", type=float, default=8, help="beats per chord")
    ap.add_argument("--ref", type=int, default=0, help="which cycle is chords only (0 = first)")
    ap.add_argument("--offset", type=float, default=0.0, help="beats from file start to the first downbeat")
    ap.add_argument("--smooth", type=int, default=15, help="reference smoothing in frames")
    ap.add_argument("--gate", type=float, default=0.5, help="melody level needed, relative to the chords")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("audio", type=Path)
    ap.add_argument("out", type=Path)
    add_args(ap)
    a = ap.parse_args()
    x, sr = sf.read(a.audio, always_2d=True)
    c, l, r, chords, melody, per_slot = split(x, sr, a)
    a.out.mkdir(parents=True, exist_ok=True)
    for n, y in (("chords", c), ("melody", l), ("rest", r)):
        sf.write(a.out / f"{n}.wav", y, sr, subtype="FLOAT")
    write_midi(a.out / "chords.mid", chords, a.bpm)
    write_midi(a.out / "melody.mid", melody, a.bpm)
    for s, ps in enumerate(per_slot):
        print(f"chord {s + 1}: {' '.join(map(name, ps))}")
    for s, e, p in melody:
        print(f"melody {s:7.2f} {e - s:5.2f} {name(p)}")
