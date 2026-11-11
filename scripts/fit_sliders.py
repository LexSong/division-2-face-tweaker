"""Rank every head for a target, and suggest slider values for the fitted heads.

The target is one photo, or a folder of photos of one person. Their ArcFace
vectors are averaged.

Each head's clips sit in <features_dir>/HeadNN/, one features file per clip,
written by scripts/extract_features.py. A frame is good when its sliders were
read and its face counts for ArcFace. A clip counts when its sliders stay the
same over its good frames, and clip names do not matter. Each clip that counts
gives one point, its ArcFace average over good frames.

A head needs a control clip: every slider at 6, recorded with the mouse
untouched. In it the face is fixed, so every change in ArcFace comes from the
idle animation. A head without one is ignored.

A head is fully swept when every slider was recorded at 0 and at 12. Only a
fully swept head is fitted: a local model predicts ArcFace from the sliders.
Per slider it has a slope, plus a curvature where that slider was recorded at
3 or more values, and the sliders are assumed to add up. The suggestion
maximizes the cosine similarity between the predicted ArcFace and the
target's, over each slider's full 0-12 range. Record the suggestion as a new
clip in the same head folder: the next run fits it in, which measures the
model exactly where it was guessing. A fitted head's score is the similarity
at the suggestion: measured when a clip already holds that setting, else
predicted. A measured score also means the suggestion has stopped changing.

A head that is not fully swept is not fitted, so its score is the measured
similarity of its control clips.

A fitted head's score is at its best setting, and the other heads' score is
at all 6. So the output ranks the two groups apart: fitted heads first, then
the rest, each from most to least similar. The ignored heads and clips come
last.

Usage: uv run scripts/fit_sliders.py <features_dir> <photo_or_folder>
"""

import sys
from abc import ABC
from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer

from face_tweaker.division2_sliders import SLIDER_CENTER
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES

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

# Idle animation axes removed from every vector before comparing. A head's
# first 30 axes hold about 87% of its idle animation, and removing more risks
# removing what makes the target recognizable.
IDLE_ANIMATION_AXES = 30


class ClipError(Exception):
    """A clip that does not count."""


class FewSlidersRead(ClipError):
    def __init__(self, read: float):
        super().__init__(f"sliders read in only {read:.0%} of frames")


class SlidersChange(ClipError):
    def __init__(self):
        super().__init__("its sliders change during the clip")


class HeadError(Exception):
    """A head that cannot be scored."""


class NoControlClip(HeadError):
    def __init__(self):
        super().__init__(f"no clip with every slider at {SLIDER_CENTER}")


class CannotFit(HeadError):
    def __init__(self):
        super().__init__("fully swept, but its clips cannot fit every slider")


@dataclass
class SliderFeatures:
    """One slider setting and the features measured at it."""

    sliders: np.ndarray  # slider values, the same in every good frame
    arcface: np.ndarray  # ArcFace of the good frames


def good_frames(d) -> np.ndarray:
    """Mask of the good frames in one clip's features: sliders read, a face
    found, and its ArcFace within MODE_DISTANCE of the clip's mode."""
    usable = d["ok"] & d["face"]
    distance = np.linalg.norm(d["arcface"] - mode(d["arcface"], usable), axis=1)
    return usable & (distance <= MODE_DISTANCE)


def mode(arcface: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """The mode of the usable frames' ArcFace, by a trimmed mean: take the mean,
    keep the TRIM_SHARE of frames closest to it, take the mean of those, and
    repeat. Frames far from the mode stop pulling the mean."""
    kept = usable.copy()
    for _ in range(MODE_ROUNDS):
        distance = np.linalg.norm(arcface - arcface[kept].mean(0), axis=1)
        kept = usable & (distance <= np.quantile(distance[usable], TRIM_SHARE))
    return arcface[kept].mean(0)


def load_clip(path: Path) -> SliderFeatures:
    """One clip's features. Raises ClipError when the clip does not count."""
    d = np.load(path)
    read = float(d["ok"].mean())
    if read < MIN_SLIDERS_READ:
        raise FewSlidersRead(read)
    good = good_frames(d)
    values = np.unique(d["sliders"][good], axis=0)
    if len(values) != 1:
        raise SlidersChange()
    return SliderFeatures(values[0], d["arcface"][good].astype(np.float64))


def target_photos(path: Path) -> list[Path]:
    """The files in path if it is a folder, else path itself."""
    if path.is_dir():
        return sorted(p for p in path.iterdir() if p.is_file())
    return [path]


def target_vector(photos: list[Path]) -> np.ndarray:
    """Average ArcFace vector of the photos."""
    analyzer = FaceAnalyzer()
    vectors = []
    for photo in photos:
        image = cv2.imread(str(photo))
        if image is None:
            raise ValueError(f"cannot read {photo}")
        faces = analyzer.analyze(image, embedding=True)
        if not faces:
            raise ValueError(f"no face in {photo}")
        vectors.append(faces[0].embedding)
    return np.mean(vectors, axis=0)


def idle_animation_axes(controls: list[SliderFeatures]) -> np.ndarray:
    """The main axes of the idle animation's spread in ArcFace, as rows, from
    a PCA of the frames of the control clips. The idle animation is the same
    for every head, but these axes are not: a head's own 60 axes capture 92%
    of its idle animation, while 60 axes from the other heads capture 46%."""
    frames = np.concatenate([c.arcface for c in controls])
    _, _, vt = np.linalg.svd(frames - frames.mean(0), full_matrices=False)
    return vt[:IDLE_ANIMATION_AXES]


def remove_axes(array: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """array with its parts along the axes removed, per row. The axes are
    orthonormal rows."""
    return array - (array @ axes.T) @ axes


def design(values: np.ndarray, curved: np.ndarray) -> np.ndarray:
    """Model inputs per row of slider values: 1, the offsets from 6, and the
    squared offsets of the sliders with a curvature term."""
    offset = values - SLIDER_CENTER
    return np.concatenate([np.ones((len(values), 1)), offset, offset[:, curved] ** 2], axis=1)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def is_fully_swept(values: np.ndarray) -> bool:
    """True when every slider was recorded at SLIDER_MIN and at SLIDER_MAX."""
    at_min = (values == SLIDER_MIN).any(axis=0)
    at_max = (values == SLIDER_MAX).any(axis=0)
    return bool((at_min & at_max).all())


class Head(ABC):
    """One head type's clips, which answer what setting looks most like a
    target. Raises NoControlClip when no clip has every slider at 6."""

    def __init__(self, name: str, samples: list[SliderFeatures]):
        self.name = name
        self.samples = samples
        self.controls = [c for c in samples if (c.sliders == SLIDER_CENTER).all()]
        if not self.controls:
            raise NoControlClip()
        self.idle_axes = idle_animation_axes(self.controls)

    def remove_idle_animation(self, array: np.ndarray) -> np.ndarray:
        return remove_axes(array, self.idle_axes)

    @abstractmethod
    def best_fit(self, target: np.ndarray) -> Fit:
        """The setting most like the target, an ArcFace vector."""


@dataclass
class Fit:
    """A head's best setting for a target."""

    head: Head
    sliders: np.ndarray
    score: float  # cosine similarity to the target
    measured: bool  # True when a clip holds this setting, else the score is predicted


class UnfittedHead(Head):
    """A head that is not fully swept. It knows only its control clips, so its
    best setting is every slider at 6."""

    def best_fit(self, target: np.ndarray) -> Fit:
        control_mean = np.mean([c.arcface.mean(0) for c in self.controls], axis=0)
        score = cosine(self.remove_idle_animation(control_mean), self.remove_idle_animation(target))
        return Fit(self, np.full(len(SLIDER_NAMES), SLIDER_CENTER), score, measured=True)


class FittedHead(Head):
    """A fully swept head, with a local model that predicts ArcFace from the
    sliders. Raises CannotFit when its clips cannot fit every slider."""

    def __init__(self, name: str, samples: list[SliderFeatures]):
        super().__init__(name, samples)
        self.values = np.array([c.sliders for c in samples])
        self.means = self.remove_idle_animation(np.array([c.arcface.mean(0) for c in samples]))
        # A curvature term needs the slider recorded at 3 or more values.
        self.curved = np.array([len(np.unique(self.values[:, s])) >= 3 for s in range(self.values.shape[1])])
        x = design(self.values, self.curved)
        if np.linalg.matrix_rank(x) < x.shape[1]:
            raise CannotFit()
        self.coef, *_ = np.linalg.lstsq(x, self.means, rcond=None)

    def predict(self, sliders: np.ndarray) -> np.ndarray:
        return design(sliders[None], self.curved)[0] @ self.coef

    def best_fit(self, target: np.ndarray) -> Fit:
        target = self.remove_idle_animation(target)

        # Coordinate ascent over whole-number values: set one slider at a time
        # to its best value, until no slider changes.
        best = np.full(len(SLIDER_NAMES), SLIDER_CENTER)
        best_score = cosine(self.predict(best), target)
        changed = True
        while changed:
            changed = False
            for s in range(len(best)):
                for value in range(SLIDER_MIN, SLIDER_MAX + 1):
                    trial = best.copy()
                    trial[s] = value
                    score = cosine(self.predict(trial), target)
                    if score > best_score + 1e-9:
                        best = trial
                        best_score = score
                        changed = True

        # When the suggestion was already recorded, its measurement beats the
        # prediction.
        recorded = (self.values == best).all(axis=1)
        measured = bool(recorded.any())
        if measured:
            best_score = cosine(self.means[recorded].mean(0), target)
        return Fit(self, best, best_score, measured)


def make_head(name: str, samples: list[SliderFeatures]) -> Head:
    """A FittedHead if the samples sweep every slider, else an UnfittedHead.
    Raises HeadError when the head cannot be scored."""
    if is_fully_swept(np.array([c.sliders for c in samples])):
        return FittedHead(name, samples)
    return UnfittedHead(name, samples)


def print_fitted(fit: Fit):
    if fit.measured:
        kind = "measured"
    else:
        kind = "predicted"
    print(f"{fit.head.name}  {fit.score:+.3f} {kind}")
    for name, value in zip(SLIDER_NAMES, fit.sliders, strict=True):
        print(f"    {name:<12} {value:2d}")
    print()


def main():
    photos = target_photos(Path(sys.argv[2]))
    print(f"Target: {sys.argv[2]}, {len(photos)} photo(s)")
    print()
    target_features = target_vector(photos)

    # Each ignored head or clip, by name, with the error that ruled it out.
    heads = []
    ignored = []
    for folder in sorted(Path(sys.argv[1]).glob("Head[0-9][0-9]")):
        samples = []
        for path in sorted(folder.glob("*.npz")):
            try:
                samples.append(load_clip(path))
            except ClipError as e:
                ignored.append((f"{folder.name}/{path.stem}", e))
        try:
            heads.append(make_head(folder.name, samples))
        except HeadError as e:
            ignored.append((folder.name, e))

    fits = [head.best_fit(target_features) for head in heads]
    fits.sort(key=lambda f: f.score, reverse=True)

    print("Fitted heads, every slider recorded at 0 and 12, by similarity at the suggestion:")
    print()
    for fit in fits:
        if isinstance(fit.head, FittedHead):
            print_fitted(fit)

    print("Heads not fitted, by measured similarity with every slider at 6:")
    for fit in fits:
        if isinstance(fit.head, UnfittedHead):
            print(f"  {fit.head.name}  {fit.score:+.3f}")

    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    main()
