"""Check that every extracted clip sits in its head folder.

extract_features.py checks only the clips it extracts. Run this full check
after moving clips or features files by hand. src/face_tweaker/control_check.py
says how a clip is judged.

Usage: uv run scripts/check_against_controls.py <features_dir>
Exits with code 1 if any clip has a problem.
"""

from pathlib import Path

import numpy as np
import typer

from face_tweaker.control_check import Controls
from face_tweaker.head_features import HEAD_FOLDERS


def main(features: Path):
    """Flag each clip that is nearer to another head's control clip than to
    its own."""
    controls = Controls.load(features)
    bad, margins = controls.check_clips(sorted(features.glob(f"{HEAD_FOLDERS}/*.npz")))
    problems = controls.problems + list(bad.values())
    for problem in problems:
        print(problem)
    print(f"{len(margins)} clips checked")
    if margins:
        print(f"margin, own control minus nearest other: min {min(margins):.3f}, median {np.median(margins):.3f}")
    if problems:
        raise typer.Exit(1)


if __name__ == "__main__":
    typer.run(main)
