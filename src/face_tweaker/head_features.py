"""Load one head's clips, by slider setting.

Each head's clips sit in <features_dir>/HeadNN/, one features file per clip,
and clip names do not matter. A setting is a tuple of the 9 slider values, in
the order of SLIDER_NAMES.
"""

from functools import cached_property
from pathlib import Path
from typing import Self

import numpy as np

from face_tweaker.clip_features import ClipError
from face_tweaker.clip_features import SliderFeatures
from face_tweaker.clip_features import load_clip
from face_tweaker.division2_sliders import SLIDER_CENTER
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES

# The head folders in a features folder.
HEAD_FOLDERS = "Head[0-9][0-9]"

Setting = tuple[int, ...]

# Idle animation axes removed from every vector before comparing. A head's
# first 30 axes hold about 87% of its idle animation, and removing more risks
# removing what makes the target recognizable.
IDLE_ANIMATION_AXES = 30

# The control setting: every slider at its centre.
CONTROL: Setting = (SLIDER_CENTER,) * len(SLIDER_NAMES)

# The endpoint settings: one slider at its minimum or maximum, every other
# slider at its centre.
ENDPOINTS: list[tuple[int, ...]] = []
for s in range(len(SLIDER_NAMES)):
    for value in (SLIDER_MIN, SLIDER_MAX):
        setting: list[int] = list(CONTROL)
        setting[s] = value
        ENDPOINTS.append(tuple(setting))


class HeadError(Exception):
    """A head that does not load."""


class NoControlClip(HeadError):
    def __init__(self):
        super().__init__(f"no clip with every slider at {SLIDER_CENTER}")


class DuplicateSetting(HeadError):
    def __init__(self, path: Path, setting: tuple[int, ...]):
        super().__init__(f"{path.stem}: a second clip at {setting}")


class Head:
    """One head type's clips, by setting. Raises NoControlClip when no clip
    has every slider at 6."""

    def __init__(self, name: str, clips: dict[tuple[int, ...], SliderFeatures]):
        self.name = name
        self.clips = clips
        if CONTROL not in clips:
            raise NoControlClip()

    @cached_property
    def _idle_animation_axes(self) -> np.ndarray:
        """The main axes of the idle animation's spread in ArcFace, as rows,
        from a PCA of the control clip's frames. The mouse stays untouched in
        the control clip, so the face is fixed, and every change in ArcFace
        comes from the idle animation. The idle animation is the same for
        every head, but these axes are not: a head's own 60 axes capture 92%
        of its idle animation, while 60 axes from the other heads capture
        46%."""
        frames = self.clips[CONTROL].arcface
        _, _, vt = np.linalg.svd(frames - frames.mean(0), full_matrices=False)
        return vt[:IDLE_ANIMATION_AXES]

    def remove_idle_animation(self, array: np.ndarray) -> np.ndarray:
        """array with its parts along the head's idle animation axes removed,
        per row."""
        axes = self._idle_animation_axes
        return array - (array @ axes.T) @ axes

    def has_all_endpoint_clips(self) -> bool:
        """True when a clip holds every endpoint setting."""
        return all(setting in self.clips for setting in ENDPOINTS)

    @classmethod
    def load(cls, folder: Path) -> Self:
        """The head in folder. Raises ClipError when one of its clips does not
        count, and HeadError when the head does not load."""
        clips = {}
        for path in sorted(folder.glob("*.npz")):
            clip = load_clip(path)
            setting = tuple(int(v) for v in clip.sliders)
            if setting in clips:
                raise DuplicateSetting(path, setting)
            clips[setting] = clip
        return cls(folder.name, clips)


def load_all_heads(features: Path) -> tuple[list[Head], list[tuple[str, Exception]]]:
    """Every head in features that loads, and each head that does not, by
    folder name, with its error."""
    heads = []
    ignored: list[tuple[str, Exception]] = []
    for folder in sorted(features.glob(HEAD_FOLDERS)):
        try:
            heads.append(Head.load(folder))
        except (ClipError, HeadError) as e:
            ignored.append((folder.name, e))
    return heads, ignored
