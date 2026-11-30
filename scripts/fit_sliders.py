"""Rank every head for a target, and suggest slider values for the fitted heads.

The target is one photo, or a folder of photos of one person. Their ArcFace
vectors are averaged.

src/face_tweaker/clip_features.py says which clips count, and
src/face_tweaker/head_features.py which heads load and which have all
endpoint clips. Each clip that counts gives one point, its ArcFace average
over good frames.

A head's control clip, every slider at 6, is recorded with the mouse
untouched. In it the face is fixed, so every change in ArcFace comes from the
idle animation.

Only a head with all endpoint clips is fitted: a linear regression predicts
ArcFace from the sliders. It assumes that each slider acts as a quadratic and
that the sliders add up. The suggestion maximizes the cosine similarity between the
predicted ArcFace and the target's, over each slider's full 0-12 range. Record
the suggestion as a new clip in the same head folder: the next run fits it in,
which measures the model exactly where it was guessing. A fitted head's score
is the similarity at the suggestion: measured when a clip already holds that
setting, else predicted. A measured score also means the suggestion has
stopped changing.

A head without all endpoint clips is not fitted, so its score is the measured
similarity of its control clip.

A fitted head's score is at its best setting, and the other heads' score is
at all 6. So the output ranks the two groups apart: fitted heads first, then
the rest, each from most to least similar. The ignored heads come last.

Usage: uv run scripts/fit_sliders.py <features_dir> <photo_or_folder>
"""

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer
from sklearn.linear_model import LinearRegression

from face_tweaker.clip_features import SliderFeatures
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import Head
from face_tweaker.head_features import load_all_heads

# Idle animation axes removed from every vector before comparing. A head's
# first 30 axes hold about 87% of its idle animation, and removing more risks
# removing what makes the target recognizable.
IDLE_ANIMATION_AXES = 30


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


def idle_animation_axes(control: SliderFeatures) -> np.ndarray:
    """The main axes of the idle animation's spread in ArcFace, as rows, from
    a PCA of the frames of the control clip. The idle animation is the same
    for every head, but these axes are not: a head's own 60 axes capture 92%
    of its idle animation, while 60 axes from the other heads capture 46%."""
    frames = control.arcface
    _, _, vt = np.linalg.svd(frames - frames.mean(0), full_matrices=False)
    return vt[:IDLE_ANIMATION_AXES]


def remove_axes(array: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """array with its parts along the axes removed, per row. The axes are
    orthonormal rows."""
    return array - (array @ axes.T) @ axes


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@dataclass
class Fit:
    """A head's best setting for a target."""

    head: Head
    sliders: np.ndarray
    score: float  # cosine similarity to the target
    measured: bool  # True when a clip holds this setting, else the score is predicted


def best_fit(head: Head, target: np.ndarray) -> Fit:
    """The setting most like the target, an ArcFace vector. A head without all
    endpoint clips knows only its control clip, so its best setting is every
    slider at 6."""
    idle_axes = idle_animation_axes(head.clips[CONTROL])
    target = remove_axes(target, idle_axes)

    def measured_score(clip: SliderFeatures) -> float:
        return cosine(remove_axes(clip.arcface.mean(0), idle_axes), target)

    if not head.has_all_endpoint_clips():
        return Fit(head, np.array(CONTROL), measured_score(head.clips[CONTROL]), measured=True)

    settings = np.array(list(head.clips))
    means = remove_axes(np.array([c.arcface.mean(0) for c in head.clips.values()]), idle_axes)
    model = LinearRegression().fit(np.hstack([settings, settings**2]), means)

    def predict(sliders: np.ndarray) -> np.ndarray:
        return model.predict(np.hstack([sliders, sliders**2])[None])[0]

    # Coordinate ascent over whole-number values: set one slider at a time
    # to its best value, until no slider changes.
    best = np.array(CONTROL)
    best_score = cosine(predict(best), target)
    changed = True
    while changed:
        changed = False
        for s in range(len(best)):
            for value in range(SLIDER_MIN, SLIDER_MAX + 1):
                trial = best.copy()
                trial[s] = value
                score = cosine(predict(trial), target)
                if score > best_score + 1e-9:
                    best = trial
                    best_score = score
                    changed = True

    # When the suggestion was already recorded, its measurement beats the
    # prediction.
    setting = tuple(int(v) for v in best)
    if setting in head.clips:
        return Fit(head, best, measured_score(head.clips[setting]), measured=True)
    return Fit(head, best, best_score, measured=False)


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

    heads, ignored = load_all_heads(Path(sys.argv[1]))
    fits = [best_fit(head, target_features) for head in heads]
    fits.sort(key=lambda f: f.score, reverse=True)

    print("Fitted heads, every slider recorded at 0 and 12, by similarity at the suggestion:")
    print()
    for fit in fits:
        if fit.head.has_all_endpoint_clips():
            print_fitted(fit)

    print("Heads not fitted, by measured similarity with every slider at 6:")
    for fit in fits:
        if not fit.head.has_all_endpoint_clips():
            print(f"  {fit.head.name}  {fit.score:+.3f}")

    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    main()
