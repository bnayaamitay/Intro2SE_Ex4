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
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

from core import car_specs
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


def load(path: PathLike) -> Tuple[Track, List[str]]:
    """Read and check a track file: the track and its warnings, or TrackFileError."""
    path = Path(path)
    try:
        track = Track.from_json(path)
    except FileNotFoundError:
        raise TrackFileError(f"{path.name}: file not found") from None
    except json.JSONDecodeError as exc:
        raise TrackFileError(f"{path.name}: not a track file (bad JSON at line {exc.lineno})") from None
    except KeyError as exc:
        raise TrackFileError(f"{path.name}: missing field {exc}") from None
    except (OSError, ValueError, TypeError, IndexError) as exc:
        raise TrackFileError(f"{path.name}: not a track file ({exc})") from None
    # a crossing: two parts of the center line closer than half a road (neighbouring arms
    # that share an edge line, as on the dark mat, are allowed)
    problems = check_track(track, min_radius_cm=0.1, gap_cm=-0.5 * float(track.widths.max()), margin_cm=0.0)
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
