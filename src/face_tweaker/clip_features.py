"""Load one clip's features, which scripts/extract_features.py caches.

A frame is good when its sliders were read and its face counts for ArcFace. A
clip counts when its sliders stay the same over its good frames.
scripts/extract_features.py applies these rules too, so a clip that does not
count is rejected at extraction.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

# A frame is good when its ArcFace lies within this L2 distance of the clip's
# mode. The idle loop turns the head to -40 degrees, and there ArcFace drifts
# away: 95% of frames turned beyond 25 degrees sit farther than 0.55, and 95%
# of the others within 0.43. At 0.50, 73-87% of each clip's frames are good,
# and they match the old rule, MediaPipe yaw within 25 degrees, in 95-100% of
# each clip. A fixed share per clip did worse, because the turn fills 11-24%
# of a clip, depending on where in the loop recording started.
MODE_DISTANCE = 0.50

# The trimmed mean that finds the mode keeps this share of frames per round,
# for MODE_ROUNDS rounds. The kept set stops changing after 2-3.
TRIM_SHARE = 0.85
MODE_ROUNDS = 5

# A clip's average stands for whole idle loops, and frames with unread sliders
# tend to come in runs, so a clip that loses many would average over only parts
# of the loop. Clips without problems read 100% of frames, and a cursor over the panel
# costs a few. A knob lost to compression once cost 75%.
MIN_SLIDERS_READ = 0.95


class ClipError(Exception):
    """A clip that does not count. It holds only its message, so it can pass
    from an extraction worker process to the main process."""


@dataclass
class SliderFeatures:
    """One slider setting and the features measured at it."""

    sliders: np.ndarray  # slider values, the same in every good frame
    arcface: np.ndarray  # ArcFace of the good frames
    farl: np.ndarray  # FaRL of the good frames


def mode(arcface: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """The mode of the usable frames' ArcFace, by a trimmed mean: take the mean,
    keep the TRIM_SHARE of frames closest to it, take the mean of those, and
    repeat. Frames far from the mode stop pulling the mean."""
    kept = usable.copy()
    for _ in range(MODE_ROUNDS):
        distance = np.linalg.norm(arcface - arcface[kept].mean(0), axis=1)
        kept = usable & (distance <= np.quantile(distance[usable], TRIM_SHARE))
    return arcface[kept].mean(0)


def good_frames(frames) -> np.ndarray:
    """Mask of the good frames in one clip's per-frame arrays: sliders read, a
    face found, and its ArcFace within MODE_DISTANCE of the clip's mode."""
    usable = frames["ok"] & frames["face"]
    distance = np.linalg.norm(frames["arcface"] - mode(frames["arcface"], usable), axis=1)
    return usable & (distance <= MODE_DISTANCE)


def summarize_frames(name: str, frames) -> SliderFeatures:
    """One clip's features, from its per-frame arrays: sliders, ok, face,
    arcface and farl. Raises ClipError when the clip does not count."""
    read = float(frames["ok"].mean())
    if read < MIN_SLIDERS_READ:
        raise ClipError(f"{name}: sliders read in only {read:.0%} of frames")
    good = good_frames(frames)
    values = np.unique(frames["sliders"][good], axis=0)
    if len(values) != 1:
        raise ClipError(f"{name}: its sliders change during the clip")
    return SliderFeatures(
        values[0], frames["arcface"][good].astype(np.float64), frames["farl"][good].astype(np.float64)
    )


def load_clip(path: Path) -> SliderFeatures:
    """One clip's features. Raises ClipError when the clip does not count."""
    return summarize_frames(path.stem, np.load(path))


def read_setting(path: Path) -> tuple[int, ...] | None:
    """The setting that most frames with read sliders show, or None when no
    frame was read. This reads only the slider arrays, so it is much faster
    than load_clip. On a clip that load_clip accepts, it gives the same
    setting."""
    d = np.load(path)
    values, counts = np.unique(d["sliders"][d["ok"]], axis=0, return_counts=True)
    if len(values) == 0:
        return None
    return tuple(int(v) for v in values[np.argmax(counts)])
