"""Bass notes, readable note lists and sound sheets for separated parts."""
import json

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, resample_poly, sosfiltfilt

FLOOR = 0.01             # quietest level that matters for attacks, relative to loud notes (energy)
LOOKBACK = 0.06          # seconds: the most a pitch reading lags behind its attack
MIN_RISE = 2             # dB: smallest jump in level that counts as a new bass attack
NAMES = "C C# D D# E F F# G G# A A# B".split()


def name(p):
    return f"{NAMES[p % 12]}{p // 12 - 1}"           # C4 = 60. Ableton calls this C3.


def yin(x, sr, fmin, fmax, hop_s=0.005):
    """Monophonic pitch (YIN). Returns frame times, Hz, and unreliability (0 = clean tone)."""
    lags, win = int(sr / fmin) + 2, int(2 * sr / fmin)
    hop = max(1, round(hop_s * sr))
    pad = np.pad(x, (win + lags) // 2)
    fr = np.lib.stride_tricks.sliding_window_view(pad, win + lags)[::hop]
    d = np.stack([((fr[:, :win] - fr[:, k:k + win]) ** 2).sum(1) for k in range(lags)], 1)
    cm = np.ones_like(d)
    cm[:, 1:] = d[:, 1:] * np.arange(1, lags) / (np.cumsum(d[:, 1:], 1) + 1e-12)
    lo = max(2, int(sr / fmax))
    hz, bad = np.zeros(len(fr)), np.ones(len(fr))
    for i, c in enumerate(cm):
        below = np.flatnonzero(c[lo:-1] < 0.15)      # first good dip avoids octave-down errors
        k = lo + (below[0] if len(below) else int(c[lo:-1].argmin()))
        while k + 1 < lags - 1 and c[k + 1] < c[k]:
            k += 1
        a, b, e = c[k - 1], c[k], c[k + 1]
        curve = a - 2 * b + e
        hz[i] = sr / (k + (0.5 * (a - e) / curve if curve > 0 else 0))
        bad[i] = b
    return np.arange(len(fr)) * hop / sr, hz, bad


def attack_times(x, sr, notes):
    """Move each note's start (seconds) back to the attack that caused it.

    Pitch can only be read once the analysis window is mostly full of the new
    note, so it reports low notes late. The attack shows up sooner as the
    steepest rise in level above 90 Hz. Level is averaged over one cycle of the
    note, or the cycles themselves would look like attacks. Notes that follow on
    with no attack start midway through the gap in the pitch reading, because
    that window is centred on the change.
    """
    y = sosfiltfilt(butter(2, 90, "high", fs=sr, output="sos"), x.mean(1)) ** 2
    ms, rises, out = sr / 1000, {}, []
    grid = np.arange(int(len(y) / ms)) * ms          # one value per millisecond
    for i, (t, _, p) in enumerate(notes):
        if p not in rises:
            cycle = 1000 / (440 * 2 ** ((p - 69) / 12))
            w, k = int(cycle * ms), max(4, round(cycle / 2))
            level = np.convolve(y, np.ones(w) / w, "same")
            # The floor stops the first trace of a note after silence counting as its attack.
            level = 10 * np.log10(level + FLOOR * np.percentile(level, 95) + 1e-12)
            level = np.interp(grid, np.arange(len(y)), level)
            rises[p] = np.zeros_like(level)
            rises[p][k:-k] = level[2 * k:] - level[:-2 * k]
        a = max(int((t - LOOKBACK) * 1000), 0)
        seg = rises[p][a:int((t + .015) * 1000)]
        gap = t - notes[i - 1][1] if i else np.inf
        if len(seg) and seg.max() > MIN_RISE:
            out.append((a + int(seg.argmax())) / 1000)
        else:
            out.append(t - gap / 2 if gap < .12 else t)
    return out


def bass_notes(x, sr, bpm):
    """Single-note bass line as [(start beat, end beat, MIDI pitch)]."""
    low = 4410
    y = resample_poly(x.mean(1), low, sr)
    t, hz, bad = yin(y, low, 30, 260)
    midi = 69 + 12 * np.log2(np.maximum(hz, 1) / 440)
    n = int(0.03 * low)
    env = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, "same"))
    db = 20 * np.log10(np.interp(t, np.arange(len(y)) / low, env) + 1e-9)
    on = (bad < 0.3) & (db > np.percentile(db, 95) - 22) & (db > -60)
    if not on.any():
        return []
    # Remove the track's overall tuning offset before rounding to semitones.
    tune = np.angle(np.exp(2j * np.pi * midi[on]).mean()) / (2 * np.pi)
    p = median_filter(np.where(on, np.round(midi - tune), -1).astype(int), 7)
    rise = np.zeros_like(db)
    rise[6:] = db[6:] - np.minimum.reduce([db[6 - k:len(db) - k] for k in range(1, 7)])
    out, s, last_hit = [], 0, 0
    for i in range(1, len(p) + 1):
        hit = i < len(p) and rise[i] > 5 and rise[i - 1] <= 5 and i - last_hit > 12
        if i == len(p) or p[i] != p[s] or hit:
            if p[s] >= 0 and t[i - 1] - t[s] >= 0.05:
                out.append((t[s], t[i - 1], int(p[s])))
            s = i
            last_hit = i if hit else last_hit
    begin = attack_times(x, sr, out)
    for i in range(1, len(out)):                     # keep notes in order, at least 30 ms apart
        begin[i] = begin[i] if begin[i] > begin[i - 1] + .03 else out[i][0]
    end = [min(n[1], b) for n, b in zip(out, begin[1:] + [np.inf])]
    return [(b * bpm / 60, e * bpm / 60, n[2]) for b, e, n in zip(begin, end, out)]


def note_list(notes, bpm, first_bar, title):
    """Text version of the MIDI. Positions are bar.beat.sixteenth of the whole track."""
    rows = [f"# {title}", f"# {bpm:g} BPM, 4/4. Note names use C4 = MIDI 60 (Ableton shows this as C3).",
            "# position = track bar.beat.sixteenth, nearest sixteenth. beat = exact beats from section start.",
            "position\tbeat\tlength_beats\tnote\tmidi"]
    for s, e, p in sorted(notes):
        q = max(0, round(s * 4))
        rows.append(f"{first_bar + q // 16}.{q // 4 % 4 + 1}.{q % 4 + 1}\t{s:.2f}\t{e - s:.2f}\t{name(p)}\t{p}")
    return "\n".join(rows) + "\n"


def part_json(notes, bpm, first_bar, bars, title, sound):
    """Notes and sound measurements in one file, for AI assistants and scripts."""
    head = {"part": title, "bpm": bpm, "time_signature": "4/4", "first_bar": first_bar, "bars": bars,
            "about": "start_beat and start_s count from the start of the section. position is the track's "
                     "bar.beat.sixteenth, to the nearest sixteenth. C4 = MIDI 60 (Ableton shows this as C3). "
                     "Loudness of individual notes is not measured. The sound was measured from a separated "
                     "stem, so it includes effects, reverb and leftover bleed.",
            "sound": sound}
    rows = []
    for s, e, p in sorted(notes):
        q = max(0, round(s * 4))
        rows.append(json.dumps({
            "position": f"{first_bar + q // 16}.{q // 4 % 4 + 1}.{q % 4 + 1}", "note": name(p), "midi": int(p),
            "start_beat": round(float(s), 3), "length_beats": round(float(e - s), 3),
            "start_s": round(float(s) * 60 / bpm, 4), "end_s": round(float(e) * 60 / bpm, 4)}))
    # One note per line keeps the file short and easy to read.
    return (json.dumps(head, indent=2)[:-2] + ',\n  "notes": [\n    ' + ",\n    ".join(rows) + "\n  ]\n}\n")


def _db(v):
    return 20 * np.log10(max(float(v), 1e-9))


def sound_sheet(x, sr, bpm, notes, title, single_notes=True):
    """Measurements that help recreate the sound on a synth, as (text, dict)."""
    mid, side = x.mean(1), (x[:, 0] - x[:, 1]) / 2
    spec = np.abs(np.fft.rfft(mid * np.hanning(len(mid)))) ** 2
    f = np.fft.rfftfreq(len(mid), 1 / sr)
    cum = np.cumsum(spec) / (spec.sum() + 1e-20)
    data = {"sides_vs_centre_db": round(_db(np.sqrt((side ** 2).mean())) - _db(np.sqrt((mid ** 2).mean())), 1),
            "half_energy_below_hz": round(float(f[np.searchsorted(cum, .5)])),
            "95_percent_energy_below_hz": round(float(f[np.searchsorted(cum, .95)]))}
    out = [f"# {title}", "Measured from a separated stem, so effects, reverb and leftover bleed are included.",
           "Use as a starting point, then compare by ear.", "",
           f"Stereo: sides are {_db(np.sqrt((side ** 2).mean())) - _db(np.sqrt((mid ** 2).mean())):+.0f} dB relative to the centre",
           f"Brightness: half the energy is below {f[np.searchsorted(cum, .5)]:.0f} Hz, 95% below {f[np.searchsorted(cum, .95)]:.0f} Hz"]
    if not single_notes or not notes:
        return "\n".join(out) + "\n", data
    spb, harm, attack, sustain, depth, rate = 60 / bpm, [], [], [], [], []
    for s, e, p in sorted(notes, key=lambda n: n[0] - n[1])[:12]:
        a, b = int(s * spb * sr), int(e * spb * sr)
        y = x[a:b]
        if len(y) < 0.1 * sr:
            continue
        f0 = 440 * 2 ** ((p - 69) / 12)
        body = y[int(len(y) * .2):int(len(y) * .9)]
        S = sum(np.abs(np.fft.rfft(c * np.hanning(len(c)), 1 << 17)) ** 2 for c in body.T)
        g = np.fft.rfftfreq(1 << 17, 1 / sr)
        harm.append([10 * np.log10(S[np.abs(g - f0 * h) < f0 * .06 * min(h, 4)].max() + 1e-12) for h in range(1, 11)])
        w = max(1, int(1.5 * sr / f0))                # envelope over 1.5 cycles
        pre = x[max(0, a - int(.03 * sr)):b]
        env = np.sqrt(np.convolve((pre ** 2).mean(1), np.ones(w) / w, "same"))
        top = env[:int(.25 * sr)].max()
        i90 = int(np.argmax(env >= .9 * top))
        under = np.flatnonzero(env[:i90 + 1] <= .2 * top)
        if len(under):                                # only notes that start from near silence
            attack.append((i90 - under[-1]) / sr * 1000)
        sustain.append(_db(np.median(env[-max(1, len(env) // 5):])) - _db(top))
        if len(y) > 0.8 * sr and p >= 48:
            bp = sosfiltfilt(butter(2, [f0 * .8, f0 * 1.25], "band", fs=sr, output="sos"), y[:, 0])
            t, hz, bad = yin(resample_poly(bp, 1, 4), sr / 4, f0 * .8, f0 * 1.25)
            c = 1200 * np.log2(hz[bad < .2] / f0)
            if len(c) > 100:
                c = c[20:-20] - np.median(c)
                w = np.hanning(len(c))
                V = 2 * np.abs(np.fft.rfft(np.clip(c, -100, 100) * w, 4096)) / w.sum()
                r = np.fft.rfftfreq(4096, .005)
                ok = (r > 2.5) & (r < 9)
                rate.append(r[ok][V[ok].argmax()])
                depth.append(V[ok].max())        # size of that wobble alone, not all drift
    if harm:
        h = np.median(np.array(harm) - np.max(harm, axis=1, keepdims=True), axis=0)
        data["harmonics_1_to_10_db"] = [round(float(v), 1) for v in h]
        data["plain_saw_harmonics_db"] = [round(-20 * float(np.log10(n)), 1) + 0.0 for n in range(1, 11)]
        out += ["Harmonics 1-10 (dB, loudest = 0): " + " ".join(f"{v:.0f}" for v in h),
                "  For comparison, a plain saw:    " + " ".join(f"{-20 * np.log10(n):.0f}" for n in range(1, 11)),
                "  and a plain square:             " + " ".join(f"{-20 * np.log10(n):.0f}" if n % 2 else "-" for n in range(1, 11))]
    if len(attack) >= 3:
        data["attack_ms"] = round(float(np.median(attack)))
        out.append(f"Attack: about {np.median(attack):.0f} ms (from {len(attack)} notes)")
    else:
        out.append("Attack: not measurable, too few notes start from near silence")
    if sustain:
        data["level_at_note_end_db"] = round(float(np.median(sustain)), 1)
        out.append(f"Level at the end of a note: {np.median(sustain):+.0f} dB relative to its start")
    if depth:
        data["pitch_movement"] = {"rate_hz": round(float(np.median(rate)), 1), "cents_either_way": round(float(np.median(depth)))}
        out.append(f"Pitch movement: {np.median(rate):.1f} Hz, about {np.median(depth):.0f} cents either way (left channel)")
    return "\n".join(out) + "\n", data
