"""Likeness to a target: the cosine similarity between ArcFace vectors, after
each head's idle animation is removed from both by
Head.remove_idle_animation.
"""

from pathlib import Path

import cv2
import numpy as np
from bareface.analysis import FaceAnalyzer
from PIL import Image
from PIL import ImageOps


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
        # The OpenCV wheel cannot decode AVIF, so Pillow reads the photo.
        # cv2.imread turned photos by their EXIF orientation, so exif_transpose
        # keeps that.
        with Image.open(photo) as file:
            rgb = np.asarray(ImageOps.exif_transpose(file).convert("RGB"))
        image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        faces = analyzer.analyze(image, embedding=True)
        if not faces:
            raise ValueError(f"no face in {photo}")
        vectors.append(faces[0].embedding)
    return np.mean(vectors, axis=0)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
