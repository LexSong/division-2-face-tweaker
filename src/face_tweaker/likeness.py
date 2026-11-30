"""Likeness to a target: the cosine similarity between ArcFace vectors, after
each head's idle animation is removed from both.

A head's control clip, every slider at 6, is recorded with the mouse
untouched. In it the face is fixed, so every change in ArcFace comes from the
idle animation.
"""

from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer

from face_tweaker.clip_features import SliderFeatures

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
