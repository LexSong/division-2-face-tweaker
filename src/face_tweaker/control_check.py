"""Find clips that sit in the wrong head folder.

ArcFace measures identity, so each clip should be nearer to its own head's
control clip than to any other head's. Moving one slider to 0 or 12 changes
the face less than switching heads: on 287 clips, the nearest other control
trailed the own control by 0.147 cosine at the least, and by 0.443 at the
median. So a clip nearer to another head's control is misplaced.

If a head's control clip is itself the misplaced one, every other clip in that
head is flagged. A head's only control clip is assumed to sit in the right
folder: it is the reference for that head, so nothing can check it. A
misplaced control clip alone in a new folder goes unnoticed.

This module reads features files directly, without Head.load, because a
misplaced clip can repeat a setting of its new head, and Head.load then
rejects the whole head.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

import numpy as np

from face_tweaker.clip_features import ClipError
from face_tweaker.clip_features import SliderFeatures
from face_tweaker.clip_features import load_clip
from face_tweaker.clip_features import read_setting
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import HEAD_FOLDERS
from face_tweaker.likeness import cosine


@dataclass
class NearestControl:
    """How near one clip is to its own head's control clip, and to the
    nearest other head's, by cosine."""

    own: float
    other: float
    other_head: str

    @property
    def margin(self) -> float:
        return self.own - self.other

    @property
    def misplaced(self) -> bool:
        return self.other > self.own


@dataclass
class Controls:
    """Each head's control clip, by head name: its path, and its mean ArcFace.
    problems holds a line for each head without exactly one control clip that
    loads."""

    paths: dict[str, Path]
    means: dict[str, np.ndarray]
    problems: list[str]

    @classmethod
    def load(cls, feature_folder: Path) -> Self:
        controls = cls({}, {}, [])
        for folder in sorted(feature_folder.glob(HEAD_FOLDERS)):
            found = [p for p in sorted(folder.glob("*.npz")) if read_setting(p) == CONTROL]
            if len(found) != 1:
                controls.problems.append(f"{folder.name}: {len(found)} control clips, so its clips are not checked")
                continue
            try:
                clip = load_clip(found[0])
            except ClipError as e:
                controls.problems.append(f"{folder.name}: control clip does not load: {e}")
                continue
            controls.paths[folder.name] = found[0]
            controls.means[folder.name] = clip.arcface.mean(0)
        return controls

    def find_nearest(self, clip: SliderFeatures, head: str) -> NearestControl:
        """Compare the clip with every head's control clip. head must have a
        control clip."""
        mean = clip.arcface.mean(0)
        own = cosine(self.means[head], mean)
        others = [(cosine(m, mean), name) for name, m in self.means.items() if name != head]
        other, other_head = max(others)
        return NearestControl(own, other, other_head)

    def check_clips(self, paths: list[Path]) -> tuple[dict[Path, str], list[float]]:
        """Compare each clip at paths, which sit in their head folders, with
        every head's control clip. Returns a problem line for each clip that
        does not load or is misplaced, by path, and the margin of each clip
        checked. A head's control clip and the clips of a head without one are
        not checked."""
        problems = {}
        margins = []
        for path in paths:
            head = path.parent.name
            if head not in self.means or path == self.paths[head]:
                continue
            try:
                clip = load_clip(path)
            except ClipError as e:
                problems[path] = f"{head}/{path.name}: does not load: {e}"
                continue
            nearest = self.find_nearest(clip, head)
            margins.append(nearest.margin)
            if nearest.misplaced:
                problems[path] = (
                    f"{head}/{path.name}: nearer to {nearest.other_head}'s control ({nearest.other:.3f})"
                    f" than to its own ({nearest.own:.3f})"
                )
        return problems, margins
