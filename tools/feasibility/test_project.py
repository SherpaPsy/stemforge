"""Checks with known answers for the bass notes, section splitting and Live set reading."""
import gzip
import json
import tempfile
from pathlib import Path

import numpy as np

from ableton import read_set
from parts import bass_notes, part_json, sound_sheet
from stemforge_project import CHORDS_ONLY, chords_bar, cut, split_other
from test_synthetic import BPM, CHORDS, PHRASE, SR, tone

rng = np.random.default_rng(0)


def score(found, truth, tol=.12):
    hit = sum(any(p == q and abs(b - s) < tol for s, _, q in found) for b, p in truth)
    return hit, len(found) - hit


def test_bass():
    lines = {"held": [(0, 2, 38), (2, 1, 41), (3, 1, 36), (4, 3.5, 34), (8, 4, 31)],
             "sixteenths": [(i / 4, .2, [38, 38, 41, 38, 50, 38, 36, 43][i % 8]) for i in range(64)],
             "rolling": [(b * 4 + q, d, p) for b in range(4) for q, d, p in
                         ((0, 1.4, 26), (1.75, .4, 38), (2.25, .2, 26), (2.5, .4, 38), (3, .2, 26), (3.25, .2, 26), (3.5, .4, 26))],
             "legato": [(i, 1, [33, 40, 36, 28][i % 4]) for i in range(16)]}
    for label, line in lines.items():
        x = np.zeros((int(17 * 60 / BPM * SR), 2))
        for b, d, p in line:
            i, y = int(b * 60 / BPM * SR), tone(p, d, rng, 1, 0, .005, .04) * .2
            x[i:i + len(y)] += y[:len(x) - i]
        x += rng.normal(0, 1e-3, x.shape)
        found = bass_notes(x, SR, BPM)
        hit, extra = score(found, [(b, p) for b, _, p in line])
        late = [min((s - b for s, _, q in found if q == p), key=abs) * 60000 / BPM for b, _, p in line
                if score(found, [(b, p)])[0]]        # missed notes are counted in `hit`
        print(f"bass {label}: {hit}/{len(line)} found, {extra} extra, starts {np.median(late):+.0f} ms (worst {max(late, key=abs):+.0f})")
        # Low notes that follow on with no attack can only be placed to within a cycle or two (15-25 ms each).
        assert abs(np.median(late)) < 12 and np.percentile(np.abs(late), 90) < 30
        assert hit >= .9 * len(line) and extra <= .1 * len(line)
    sheet = sound_sheet(x, SR, BPM, [(b, b + d, p) for b, d, p in line], "saw")[0]
    h = [float(v) for v in next(l for l in sheet.splitlines() if l.startswith("Harm")).split(":")[1].split()]
    assert all(abs(v + 20 * np.log10(n)) < 2 for n, v in enumerate(h, 1)), h
    print("sound sheet: saw harmonics within 2 dB")


def test_vibrato():
    t = np.arange(int(2 * SR)) / SR
    cents = 15 * np.sin(2 * np.pi * 5 * t)
    ph = 2 * np.pi * np.cumsum(349.2 * 2 ** (cents / 1200)) / SR
    x = np.repeat(sum(np.sin(h * ph) / h for h in range(1, 9))[:, None] * .1, 2, 1)
    line = next(l for l in sound_sheet(x, SR, BPM, [(0, 2 * BPM / 60, 65)], "v")[0].splitlines() if l.startswith("Pitch"))
    rate, depth = float(line.split()[2]), float(line.split()[5])
    print(f"vibrato: measured {rate} Hz, {depth} cents (true 5 Hz, 15 cents)")
    assert abs(rate - 5) < .4 and abs(depth - 15) < 3


def test_split_away_from_reference():
    """A section that does not contain the chords-only loop, starting part-way through a loop."""
    n = int(100 * 60 / BPM * SR)
    pad, lead = np.zeros((n, 2)), np.zeros((n, 2))
    put = lambda buf, b, y: buf[int(b * 60 / BPM * SR):][:len(y)].__iadd__(y[:n - int(b * 60 / BPM * SR)])
    for c in range(3):
        for s, ch in enumerate(CHORDS):
            for p in ch:
                put(pad, c * 32 + s * 8, tone(p, 8, rng, 5, .12, .05, .4) * .05)
    truth = [(st + b - 48, p) for st in (48, 64) for b, _, p in PHRASE]
    for st in (32, 48, 64, 80):
        for b, d, p in PHRASE:
            put(lead, st + b, tone(p, d, rng, 2, .05, .01, .2) * .12)
    parts = split_other(pad + lead, SR, BPM, 48, 32, 0, 32, 8)
    chords = sorted({(round(s), p) for s, _, p in parts["chords"][1]})
    want = sorted((i * 8, p) for i, k in enumerate((2, 3, 0, 1)) for p in CHORDS[k])
    assert chords == want, chords
    hit, extra = score(parts["melody"][1], truth, .25)
    print(f"section without the reference: chords correct, melody {hit}/{len(truth)}, {extra} extra")
    assert hit >= .85 * len(truth)
    x = cut(pad + lead, SR, BPM, 48, 32)
    err = np.abs(sum(p[0] for p in parts.values()) - x).max()
    print(f"parts sum to the original: largest error {20 * np.log10(err + 1e-12):.0f} dB")
    assert err < 1e-4


def test_live_set():
    clip = lambda stem, warp, start, off, disabled="false": f"""<AudioClip><CurrentStart Value="{start}"/><Disabled Value="{disabled}"/>
        <Loop><LoopStart Value="{off}"/><StartRelative Value="0"/></Loop><IsWarped Value="{warp}"/>
        <WarpMarkers><WarpMarker SecTime="0" BeatTime="0"/><WarpMarker SecTime="1" BeatTime="2"/></WarpMarkers>
        <SampleRef><FileRef><Path Value="/gone/Song ({stem}).wav"/></FileRef></SampleRef></AudioClip>"""
    xml = f"""<Ableton><Tempo><Manual Value="120"/></Tempo>
        <Locator><Time Value="64"/><Name Value="Drop"/></Locator><Locator><Time Value="0"/><Name Value="Intro"/></Locator>
        {clip('Bass', 'true', 40, 8)}{clip('Others', 'false', 40, 4)}{clip('Drums', 'true', 0, 0, 'true')}</Ableton>"""
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "Samples/Processed/Stems"
        folder.mkdir(parents=True)
        for s in ("Bass", "Others", "Drums"):
            (folder / f"Song ({s}).wav").touch()
        (Path(d) / "x.als").write_bytes(gzip.compress(xml.encode()))
        live = read_set(Path(d) / "x.als")
    assert live.bpm == 120 and live.locators == [(0, "Intro"), (64, "Drop")]
    # 8 beats into a warped clip and 4 s into an unwarped one are the same place at 120 BPM.
    assert live.stems.file_start == 32 and set(live.stems.files) == {"bass", "other"}
    print("Live set: tempo, locators and clip positions correct")


def test_chords_markers():
    assert [chords_bar(b, [81, 177]) for b in (41, 81, 129, 176, 177, 209)] == [None, 81, 81, 81, 177, 177]
    assert all(CHORDS_ONLY.fullmatch(n) for n in ("Chords", "chords only", "Chords 2", "chords only 2"))
    assert not any(CHORDS_ONLY.fullmatch(n) for n in ("Drop", "Chords build"))
    print("chords markers: each section uses the right loop")


def test_json():
    notes = [(0.02, 1.5, 65), (17.75, 18, 64)]
    d = json.loads(part_json(notes, 120, 129, 16, "Drop_melody", {"attack_ms": 5}))
    assert [n["position"] for n in d["notes"]] == ["129.1.1", "133.2.4"]
    assert d["notes"][1]["start_s"] == 8.875 and d["notes"][0]["note"] == "F4" and d["sound"]["attack_ms"] == 5
    assert json.loads(part_json([], 120, 1, 16, "x", {}))["notes"] == []
    print("json: valid, positions and times correct")


if __name__ == "__main__":
    test_json()
    test_chords_markers()
    test_live_set()
    test_bass()
    test_vibrato()
    test_split_away_from_reference()
