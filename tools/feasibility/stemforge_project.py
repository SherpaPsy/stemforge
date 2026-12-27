"""Phase 0b workflow: turn the stems in an Ableton project into named sections, parts and MIDI.

    python stemforge_project.py "/path/to/My Project"

Reads tempo, locators and Live's own separated stems from the newest set in the
project, and writes everything to a `stemforge` folder inside it. The set and
its samples are only read. Each named locator starts a section. A locator called
"chords only" (or "chords") marks where one full chord loop plays without the melody.
If the chords change later in the track, add another: each section uses the
latest one at or before its start. Sections before the first are not split.
"""
import argparse
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from ableton import find_set, read_set
from parts import bass_notes, note_list, part_json, sound_sheet
from split_by_reference import split, write_midi

STEMS = ("drums", "bass", "vocals", "other")
CHORDS_ONLY = re.compile(r"chords( only)?( ?\d+)?", re.I)     # locator names


def cut(x, sr, bpm, start, beats):
    """Audio from `start` (beats from the first sample), padded with silence past either end."""
    a, n = round(start * 60 / bpm * sr), round(beats * 60 / bpm * sr)
    out = np.zeros((n, x.shape[1]))
    lo, hi = max(a, 0), min(a + n, len(x))
    if hi > lo:
        out[lo - a:hi - a] = x[lo:hi]
    return out


def activity(x, sr, bpm):
    """(label, share of beats with sound, level in dBFS of those beats)"""
    n = int(60 / bpm * sr)
    rms = np.sqrt((x[:len(x) // n * n].reshape(-1, n, x.shape[1]) ** 2).mean((1, 2)))
    on = rms > 10 ** (-50 / 20)
    share = on.mean()
    level = 20 * np.log10(np.sqrt((rms[on] ** 2).mean())) if on.any() else -np.inf
    return ("empty" if share < .05 else "sparse" if share < .4 else "active"), share, level


def split_other(x, sr, bpm, start, beats, ref, cycle, slot):
    """Split a section of `other`, learning the chords from the loop at `ref`.

    If the section does not contain that loop, put a copy in front of it and
    remove it again afterwards. The section is first extended back to the start
    of a chord loop so the two line up.
    """
    lead = (start - ref) % cycle
    first = start - lead
    k = (ref - first) / cycle
    inside = lead == 0 and 0 <= k and ref + cycle <= start + beats
    y = cut(x, sr, bpm, first, lead + beats)
    skip = lead
    if not inside:
        y, skip, k = np.concatenate([cut(x, sr, bpm, ref, cycle), y]), lead + cycle, 0
    args = SimpleNamespace(bpm=bpm, cycle=cycle, slot=slot, ref=int(k), offset=0.0, smooth=15, gate=0.5)
    c, m, r, cn, mn, _ = split(y, sr, args)
    trim = lambda ns: [(max(s - skip, 0), min(e - skip, beats), p) for s, e, p in ns if e - skip > .1 and s < skip + beats]
    return {"chords": (cut(c, sr, bpm, skip, beats), trim(cn)),
            "melody": (cut(m, sr, bpm, skip, beats), trim(mn)),
            "rest": (cut(r, sr, bpm, skip, beats), None)}


def progress(done, total, message):
    print(f"[{100 * done // total:3d}%] {message}", flush=True)


def chords_bar(section_bar, chord_bars):
    """The chords-only loop to use for a section, or None if it comes before the first one."""
    return max((b for b in chord_bars if b <= section_bar), default=None)


def parse_section(s):
    m = re.fullmatch(r"([^=/\\]+)=(\d+)(?::(\d+))?", s)
    if not m:
        raise argparse.ArgumentTypeError("use Name=startbar or Name=startbar:bars, for example Drop=81:16")
    return m[1].strip(), int(m[2]), int(m[3]) if m[3] else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path, help="Ableton project folder, or one .als file inside it")
    ap.add_argument("--section", type=parse_section, action="append", help="Name=startbar[:bars]; replaces the locators")
    ap.add_argument("--bars", type=int, default=16, help="section length in bars (default 16)")
    ap.add_argument("--chords-only", type=int, metavar="BAR", action="append",
                    help="bar where one chord loop plays without melody; repeat if the chords change")
    ap.add_argument("--loop-bars", type=int, default=8, help="length of the chord loop (default 8)")
    ap.add_argument("--chord-bars", type=float, default=2, help="bars per chord (default 2)")
    ap.add_argument("--offset", type=float, default=0.0, help="beats the music sits behind Ableton's grid")
    ap.add_argument("--overwrite", action="store_true", help="replace files from an earlier run")
    a = ap.parse_args()

    is_set = a.project.suffix == ".als"
    live = read_set(a.project) if is_set else find_set(a.project)
    if live is None:
        sys.exit("No separated stems found. In Live, right-click the clip, choose Separate Stems, then save the set.")
    bpm, st = live.bpm, live.stems
    out = (a.project.parent if is_set else a.project) / "stemforge"

    print(f"Reading {live.path.name} in {live.path.parent}", flush=True)
    audio, sr = {}, None
    for s, f in st.files.items():
        print(f"  loading {s} stem", flush=True)
        audio[s], rate = sf.read(f, always_2d=True)
        audio[s] = audio[s] if audio[s].shape[1] > 1 else np.repeat(audio[s], 2, axis=1)
        if sr not in (None, rate):
            sys.exit("The stems have different sample rates.")
        sr = rate
    total = min(map(len, audio.values())) / sr * bpm / 60

    # Sections as (name, first bar, bars). Bars count from 1, as in Live.
    marks = [(round(b / 4) + 1, n) for b, n in live.locators if n]
    ref_bars = sorted(a.chords_only or [b for b, n in marks if CHORDS_ONLY.fullmatch(n)])
    sections = [(n, b, c or a.bars) for n, b, c in a.section or []]
    if not sections:
        sections = [(n, b, a.bars) for b, n in marks if not CHORDS_ONLY.fullmatch(n)]
    if not sections:
        first, bars = round(st.file_start / 4) + 1, round(total / 4)
        sections = [(f"Bars{first}-{first + bars - 1}", first, bars)]
    seen, named = {}, []
    for n, b, c in sections:
        n = re.sub(r"[^\w\-]+", "_", n).strip("_") or "Section"
        seen[n] = seen.get(n, 0) + 1
        named.append((n if seen[n] == 1 else f"{n}{seen[n]}", b, c))

    where = lambda bar: (bar - 1) * 4 - st.file_start + a.offset     # beats into the stem files
    covered = lambda bar, bars: where(bar) > -1 and where(bar) + bars * 4 < total + 1
    todo = [s for s in named if covered(*s[1:])]
    for b in ref_bars:
        if not covered(b, a.loop_bars):
            sys.exit(f"The chords-only loop at bar {b} is outside the stems.")

    old = [p for n, *_ in todo for p in out.glob(f"*/{n}_*")]
    if old and not a.overwrite:
        sys.exit(f"{len(old)} files for these sections already exist in {out}. Use --overwrite to replace them.")

    report = [f"Set: {live.path.name}", f"Stems: {st.label}",
              f"Tempo: {bpm:g} BPM, music {a.offset:g} beats behind the grid (removed from every file)",
              f"Chords-only loops: {', '.join(f'bar {b}' for b in ref_bars) or 'none, so other was not split'}", ""]
    for n, b, c in named:
        if (n, b, c) not in todo:
            report.append(f"{n}: SKIPPED, bars {b}-{b + c - 1} are not covered by the stems")

    def save(folder, stem, x=None, notes=None, first_bar=1, bars=1, single=True):
        d = out / folder
        d.mkdir(parents=True, exist_ok=True)
        if x is not None:
            sf.write(d / f"{stem}.wav", x, sr, subtype="PCM_24" if np.abs(x).max() < 1 else "FLOAT")
        if notes is not None:
            write_midi(d / f"{stem}.mid", notes, bpm)
            (d / f"{stem}_notes.txt").write_text(note_list(notes, bpm, first_bar, stem))
            text, sound = sound_sheet(x, sr, bpm, notes, stem, single)
            (d / f"{stem}_sound.txt").write_text(text)
            (d / f"{stem}.json").write_text(part_json(notes, bpm, first_bar, bars, stem, sound))

    print("\n".join(["", *report]), flush=True)
    steps, done = len(todo) * len(STEMS), 0
    for i, (n, b, c) in enumerate(todo, 1):
        print(flush=True)
        ref_bar = chords_bar(b, ref_bars)
        report.append(f"{n}: bars {b}-{b + c - 1}, "
                      + (f"chords learned from bar {ref_bar}" if ref_bar else "other not split (no chords-only loop before it)"))
        progress(done, steps, f"Section {i} of {len(todo)}: " + report[-1])
        listed = len(report)
        for s in STEMS:
            job = {"bass": "saving audio and finding notes", "other": "saving audio, splitting chords and melody" if ref_bar
                   else "saving audio"}.get(s, "saving audio")
            progress(done, steps, f"  {n} {s}: {job}")
            done += 1
            if s not in audio:
                report.append(f"  {s:7} missing from the set")
                continue
            x = cut(audio[s], sr, bpm, where(b), c * 4)
            label, share, level = activity(x, sr, bpm)
            report.append(f"  {s:7} {label:7} sound in {share:4.0%} of beats" + (f", {level:.0f} dBFS" if share else ""))
            if label == "empty":
                continue
            notes = bass_notes(x, sr, bpm) if s == "bass" else None
            save(s, f"{n}_{s}", x, notes, b, c)
            if notes is not None:
                report.append(f"          {len(notes)} notes")
            if s == "other" and ref_bar:
                parts = split_other(audio[s], sr, bpm, where(b), c * 4, where(ref_bar), a.loop_bars * 4, a.chord_bars * 4)
                for p, (y, ns) in parts.items():
                    save(s, f"{n}_{p}", y, ns, b, c, single=p == "melody")
                    lab, sh, lev = activity(y, sr, bpm)
                    report.append(f"    {p:7} {lab:7} {'' if ns is None else f'{len(ns)} notes'}")
        print("\n".join("      " + line for line in report[listed:]), flush=True)
    progress(1, 1, "Finished")
    out.mkdir(exist_ok=True)
    (out / "report.txt").write_text("\n".join(report) + "\n")
    print(f"\nFiles and report.txt are in {out}")


if __name__ == "__main__":
    main()
