"""
Saved tracks: one JSON file per track in tracks/ at the project root, in the same
format as the traced tracks (sim/tracks/*.json). The file's "name" is the title the
user chose, in any language.

    path = save(load_track("random:7"), "My favorite S")
    track, warnings = load(path)

The full shape is saved, not the random number, so a saved track stays the same even
if the track generator changes. A file loaded from elsewhere is checked first: its road
must stay on its sheet and never cross itself. A turn tighter than the car can take is
allowed, with a warning.
"""

from __future__ import annotations

import copy
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

from core import car_specs
from sim.draw import FLOORS
from sim.generate import check_track
from sim.track import Track, tightest_turn_cm

TRACKS_HOME = Path(__file__).resolve().parents[1] / "tracks"
_FORBIDDEN = re.compile(r'[\\/:*?"<>|\x00-\x1f]')

PathLike = Union[str, Path]


class TrackFileError(ValueError):
    """A track file that cannot be used; the message names the file and the reason."""


@dataclass
class SavedTrack:
    title: str
    path: Path


def slug(title: str) -> str:
    """A file-safe name for a title (letters of any language are kept)."""
    s = _FORBIDDEN.sub("", title).strip().replace(" ", "_").strip("._")
    return s or "track"


def list_saved(folder: PathLike = TRACKS_HOME) -> List[SavedTrack]:
    """The saved tracks, sorted by title. Files that cannot be read are left out."""
    out = []
    for path in sorted(Path(folder).glob("*.json")):
        try:
            title = json.loads(path.read_text(encoding="utf-8"))["name"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        out.append(SavedTrack(str(title), path))
    return sorted(out, key=lambda s: (s.title.casefold(), s.path.name))


def find(title: str, folder: PathLike = TRACKS_HOME) -> Optional[Path]:
    """The file of the saved track with this title, or None."""
    return next((s.path for s in list_saved(folder) if s.title == title), None)


def save(track: Track, title: str, folder: PathLike = TRACKS_HOME) -> Path:
    """Save the track under a title; returns the new file (an existing one is never overwritten)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = base = slug(title)
    n = 1
    while (folder / f"{stem}.json").exists():
        n += 1
        stem = f"{base}_{n}"
    named = copy.copy(track)
    named.name = title
    path = folder / f"{stem}.json"
    named.to_json(path)
    return path


STYLES = ("white_paper", "pink_paper", "dark_mat")
MAX_SHEET_CM = 2000.0


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _field_problem(d) -> Optional[str]:
    """What is wrong with the fields of a track file (None if nothing)."""
    if not isinstance(d, dict):
        return "not a track file (not a JSON object)"
    for key in ("name", "style", "floor", "sheet_cm", "width_cm", "control_points"):
        if key not in d:
            return f"missing field '{key}'"
    if not isinstance(d["name"], str):
        return "name must be text"
    if d["style"] not in STYLES:
        return f"style must be one of {', '.join(STYLES)}"
    if d["floor"] not in FLOORS:
        return f"floor must be one of {', '.join(FLOORS)}"
    sheet = d["sheet_cm"]
    if not (isinstance(sheet, list) and len(sheet) == 2 and all(_number(v) and 0 < v <= MAX_SHEET_CM for v in sheet)):
        return f"sheet_cm must be [width, height] in cm (0 to {MAX_SHEET_CM:g})"
    pts = d["control_points"]
    if not (isinstance(pts, list) and len(pts) >= 3
            and all(isinstance(q, list) and len(q) == 2 and all(_number(v) for v in q) for q in pts)):
        return "control_points must be at least 3 points [x, y] in cm"
    width = d["width_cm"]
    widths = width if isinstance(width, list) else [width]
    if isinstance(width, list) and len(width) != len(pts):
        return "width_cm must be one number or one per control point"
    if not all(_number(v) and 0 < v < min(sheet) for v in widths):
        return "width_cm must be more than 0 and less than the sheet"
    line = d.get("line_cm", 1.0)
    if not (_number(line) and 0 < line < min(widths)):
        return "line_cm must be more than 0 and less than the road width"
    if not isinstance(d.get("center_line", True), bool):
        return "center_line must be true or false"
    return _drawn_problem(d)


def _points(v, least: int) -> bool:
    return isinstance(v, list) and len(v) >= least and all(
        isinstance(q, list) and len(q) == 2 and all(_number(c) for c in q) for q in v)


def _drawn_problem(d) -> Optional[str]:
    """What is wrong with the lines a file gives as they are drawn (None if nothing)."""
    if d.get("surface", "tiles") not in car_specs.SURFACES:
        return f"surface must be one of {', '.join(car_specs.SURFACES)}"
    for key in ("left_line", "right_line"):
        if key in d and not _points(d[key], 3):
            return f"{key} must be at least 3 points [x, y] in cm"
    if "dashes" in d and not (isinstance(d["dashes"], list) and all(_points(dash, 2) for dash in d["dashes"])):
        return "dashes must be lists of at least 2 points [x, y] in cm"
    marks = d.get("marks", [])
    if not (isinstance(marks, list) and all(
            isinstance(m, dict) and _points(m.get("points"), 3) and isinstance(m.get("bgr"), list)
            and len(m["bgr"]) == 3 and all(_number(c) and 0 <= c <= 255 for c in m["bgr"]) for m in marks)):
        return "marks must each have bgr (3 numbers 0-255) and at least 3 points"
    return None


def load(path: PathLike) -> Tuple[Track, List[str]]:
    """Read and check a track file: the track and its warnings, or TrackFileError."""
    path = Path(path)
    try:
        problem = _field_problem(json.loads(path.read_text(encoding="utf-8")))
        if problem:
            raise TrackFileError(f"{path.name}: {problem}")
        track = Track.from_json(path)
    except FileNotFoundError:
        raise TrackFileError(f"{path.name}: file not found") from None
    except json.JSONDecodeError as exc:
        raise TrackFileError(f"{path.name}: not a track file (bad JSON at line {exc.lineno})") from None
    except KeyError as exc:
        raise TrackFileError(f"{path.name}: missing field {exc}") from None
    except TrackFileError:
        raise
    except (OSError, ValueError, TypeError, IndexError) as exc:
        raise TrackFileError(f"{path.name}: not a track file ({exc})") from None
    # a crossing: two parts of the center line closer than half a road (neighbouring arms
    # that share an edge line, as on the dark mat, are allowed)
    try:
        problems = check_track(track, min_radius_cm=0.1, gap_cm=-0.5 * float(track.widths.max()), margin_cm=0.0)
    except (ValueError, TypeError, IndexError, FloatingPointError) as exc:
        raise TrackFileError(f"{path.name}: not a track file ({exc})") from None
    if problems:
        raise TrackFileError(f"{path.name}: {'; '.join(problems)}")
    warnings = []
    tightest = tightest_turn_cm(track)
    if tightest < car_specs.MIN_TURN_RADIUS_CM:
        warnings.append(f"tight turn: {tightest:.1f} cm")
    return track, warnings


def import_file(path: PathLike, folder: PathLike = TRACKS_HOME) -> Tuple[Path, List[str]]:
    """Check a track file from elsewhere and save a copy among the saved tracks."""
    track, warnings = load(path)
    title = track.name or Path(path).stem
    return save(track, title, folder), warnings


def delete(path: PathLike) -> None:
    Path(path).unlink(missing_ok=True)
