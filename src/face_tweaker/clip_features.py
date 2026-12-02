"""One clip's features, which scripts/extract_features.py summarizes from
its frames and saves. docs/clip-cache.md says what the features file holds.

A frame is good when its sliders were read and its face counts for ArcFace. A
clip counts when its sliders stay the same over its good frames.
scripts/extract_features.py applies these rules too, so a clip that does not
count is rejected at extraction.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from face_tweaker.division2_sliders import SLIDER_CENTER
from face_tweaker.division2_sliders import SLIDER_NAMES

# The control setting: every slider at its centre.
CONTROL: tuple[int, ...] = (SLIDER_CENTER,) * len(SLIDER_NAMES)

# The features file suffix of a control clip, and of any other clip.
CONTROL_SUFFIX = ".control.npz"
OTHER_SUFFIX = ".npz"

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
class ClipFeatures:
    """One clip's slider setting and the features measured at it."""

    setting: tuple[int, ...]  # slider values, the same in every good frame
    arcface_mean: np.ndarray  # mean ArcFace of the good frames
    farl_mean: np.ndarray  # mean FaRL of the good frames
    # A control clip's idle animation axes: the rows of an SVD of its good
    # frames' ArcFace, largest first. None for any other clip.
    idle_animation_axes: np.ndarray | None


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


def summarize_frames(name: str, frames) -> ClipFeatures:
    """One clip's features, from its per-frame arrays: sliders, ok, face,
    arcface and farl. Raises ClipError when the clip does not count."""
    read = float(frames["ok"].mean())
    if read < MIN_SLIDERS_READ:
        raise ClipError(f"{name}: sliders read in only {read:.0%} of frames")
    good = good_frames(frames)
    values = np.unique(frames["sliders"][good], axis=0)
    if len(values) != 1:
        raise ClipError(f"{name}: its sliders change during the clip")
    arcface = frames["arcface"][good].astype(np.float64)
    farl = frames["farl"][good].astype(np.float64)
    setting = tuple(int(v) for v in values[0])
    axes = None
    if setting == CONTROL:
        _, _, axes = np.linalg.svd(arcface - arcface.mean(0), full_matrices=False)
    return ClipFeatures(setting, arcface.mean(0), farl.mean(0), axes)


# save_clip and load_clip store the setting under the key "sliders", its name
# when data/features was extracted. Renaming the key makes every features
# file unreadable until all clips are extracted again, about 1.5 h.
def save_clip(path: Path, clip: ClipFeatures):
    path.parent.mkdir(parents=True, exist_ok=True)
    if clip.idle_animation_axes is None:
        np.savez(path, sliders=np.array(clip.setting), arcface_mean=clip.arcface_mean, farl_mean=clip.farl_mean)
    else:
        np.savez(
            path,
            sliders=np.array(clip.setting),
            arcface_mean=clip.arcface_mean,
            farl_mean=clip.farl_mean,
            idle_animation_axes=clip.idle_animation_axes,
        )


def load_clip(path: Path) -> ClipFeatures:
    d = np.load(path)
    axes = None
    if "idle_animation_axes" in d:
        axes = d["idle_animation_axes"]
    return ClipFeatures(tuple(int(v) for v in d["sliders"]), d["arcface_mean"], d["farl_mean"], axes)


def features_clip_name(path: Path) -> str:
    """The name of the clip that a features file belongs to. Clip names
    contain dots, so Path.stem would keep ".control"."""
    return path.name.removesuffix(CONTROL_SUFFIX).removesuffix(OTHER_SUFFIX)
