"""Likeness to a target: the cosine similarity between ArcFace vectors, after
each head's idle animation is removed from both by
Head.remove_idle_animation.
"""

from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer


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


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
