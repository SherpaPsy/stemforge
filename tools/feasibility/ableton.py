"""Read tempo, locators and separated-stem clips from an Ableton Live set. Never writes to it."""
import gzip
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

STEM_FILE = re.compile(r"^(.*) \((Drums|Bass|Vocals|Others)\)\.wav$")   # Live's own naming
STEM_NAME = {"Drums": "drums", "Bass": "bass", "Vocals": "vocals", "Others": "other"}


@dataclass
class StemSet:
    label: str
    files: dict          # stem name -> Path
    file_start: float    # arrangement beat at which the files' first sample plays


@dataclass
class LiveSet:
    path: Path
    bpm: float
    locators: list       # (beat, name), in time order
    stems: StemSet


def _val(node, path):
    found = node.find(path)
    if found is None:
        raise ValueError(f"unexpected Live set format: no {path}")
    return found.get("Value")


def _file_start(clip, bpm):
    """Arrangement beat of the audio file's first sample."""
    start = float(_val(clip, "CurrentStart"))
    offset = float(_val(clip, "Loop/LoopStart")) + float(_val(clip, "Loop/StartRelative"))
    if _val(clip, "IsWarped") != "true":
        return start - offset * bpm / 60             # unwarped clips are measured in seconds
    marks = [(float(m.get("SecTime")), float(m.get("BeatTime"))) for m in clip.iter("WarpMarker")]
    (s0, b0) = marks[0]
    for s, b in marks[1:]:
        if abs((b - b0) - (s - s0) * bpm / 60) > 0.02:
            raise ValueError("a stem clip is time-stretched: turn Warp off on the stems, or match the set tempo")
    return start - offset + b0 - s0 * bpm / 60


def read_set(path):
    path = Path(path)
    root = ET.fromstring(gzip.open(path).read())
    bpm = next(float(t.find("Manual").get("Value")) for t in root.iter("Tempo") if t.find("Manual") is not None)
    locators = sorted((float(_val(l, "Time")), _val(l, "Name").strip()) for l in root.iter("Locator"))
    sets = {}
    for clip in root.iter("AudioClip"):
        ref = clip.find("SampleRef/FileRef/Path")
        m = STEM_FILE.match(Path(ref.get("Value")).name) if ref is not None else None
        if not m or _val(clip, "Disabled") == "true":
            continue
        # Prefer the copy inside this project, in case the project was moved.
        f = path.parent / "Samples/Processed/Stems" / m[0]
        f = f if f.exists() else Path(ref.get("Value"))
        if f.exists():
            sets.setdefault((m[1], round(_file_start(clip, bpm), 3)), {})[STEM_NAME[m[2]]] = f
    if not sets:
        return None
    # Several separations in one set: use the most recent.
    (label, start), files = max(sets.items(), key=lambda kv: max(f.stat().st_mtime for f in kv[1].values()))
    return LiveSet(path, bpm, locators, StemSet(label, files, start))


def find_set(project):
    """Most recently saved .als in the project folder that contains separated stems."""
    for als in sorted(Path(project).glob("*.als"), key=lambda p: p.stat().st_mtime, reverse=True):
        if als.name.startswith("._"):                # macOS metadata files on external drives
            continue
        live = read_set(als)
        if live:
            return live
    return None
