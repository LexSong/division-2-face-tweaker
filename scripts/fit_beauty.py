"""Rank every head by its beauty score, and suggest the next clip for the
fitted heads.

The beauty score is the SCUT-FBP5500 rating, 1 to 5, predicted from FaRL's
embedding of the whole head. src/face_tweaker/beauty.py holds it.
src/face_tweaker/clip_features.py says which clips count, and
src/face_tweaker/head_features.py which heads load and which have all
endpoint clips. Each clip that counts gives one point, the mean score of its
good frames.

Only a head with all endpoint clips is fitted:
src/face_tweaker/slider_model.py predicts the score from the sliders.

A single clip's score is partly noise: clips scatter about 0.03 around the
fit. So a fitted head's scores all come from the model. Its best clip is the
recorded setting that the model rates highest. The next clip is the model's
best setting, and its projection is the model's score there. The gain is the
projection minus the model's score at the best clip, so a gain near 0 means
another clip is unlikely to help. Fitted heads rank by projection.

A head without all endpoint clips is not fitted, so its score is the measured
score of its control clip, every slider at 6.

A head's clips should come from one session. The head crop also holds the
vest and the background, and when they changed between two sessions of
Head04, the score moved 0.1, as much as one slider moves it.

Usage: uv run scripts/fit_beauty.py <features_dir> [head, e.g. head08]
"""

from pathlib import Path
from typing import Annotated

import typer

from face_tweaker.beauty import BeautyModel
from face_tweaker.beauty import clip_beauty
from face_tweaker.beauty import load_beauty
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import HEAD_FOLDERS
from face_tweaker.head_features import Head
from face_tweaker.head_features import load_all_heads


def load_one_head(features: Path, name: str) -> Head:
    """The head folder whose name matches, ignoring case."""
    folders = [f for f in features.glob(HEAD_FOLDERS) if f.name.lower() == name.lower()]
    if not folders:
        raise typer.BadParameter(f"no head folder {name} in {features}")
    return Head.load(folders[0])


def main(features: Path, head: Annotated[str | None, typer.Argument()] = None):
    """Rank every head, or with head, such as head08, fit only that head."""
    beauty = load_beauty()
    if head is None:
        heads, ignored = load_all_heads(features)
    else:
        heads, ignored = [load_one_head(features, head)], []

    fitted = []
    unfitted = []
    for h in heads:
        if h.has_all_endpoint_clips():
            fitted.append((h.name, BeautyModel(h, beauty)))
        else:
            unfitted.append((clip_beauty(h.clips[CONTROL], beauty), h.name))
    fitted.sort(key=lambda f: f[1].predict(f[1].best_setting), reverse=True)
    unfitted.sort(reverse=True)

    if fitted:
        print("Fitted heads, every slider recorded at 0 and 12, by projection:")
        print()
    for name, model in fitted:
        best = model.best_recorded
        next = model.best_setting
        projection = model.predict(next)
        print(f"{name}  projected {projection:.3f} ({projection - model.predict(best):+.3f})")
        print(f"    {'':<12} next  best")
        for slider, next_value, best_value in zip(SLIDER_NAMES, next, best, strict=True):
            print(f"    {slider:<12} {next_value:4d}  {best_value:4d}")
        print()

    if unfitted:
        print("Heads not fitted, by measured beauty with every slider at 6:")
    for score, name in unfitted:
        print(f"  {name}  {score:.3f}")

    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    typer.run(main)
