"""Rank every head by its best beauty score, and suggest slider values for the
fitted heads.

The beauty score is the SCUT-FBP5500 rating, 1 to 5, predicted from FaRL's
embedding of the whole head. src/face_tweaker/beauty.py holds it.
src/face_tweaker/clip_features.py says which clips count, and
src/face_tweaker/head_features.py which heads load and which have all
endpoint clips. Each clip that counts gives one point, the mean score of its
good frames.

Only a head with all endpoint clips is fitted: a linear regression predicts
the score from the sliders. It assumes that each slider acts as a quadratic
and that the sliders add up. Because they add up, each slider's best value does not depend
on the others, so each is chosen on its own. A fitted head's score is at the
suggestion: measured when a clip already holds that setting, else predicted.

A head without all endpoint clips is not fitted, so its score is the measured
score of its control clip, every slider at 6.

A head's clips should come from one session. The head crop also holds the
vest and the background, and when they changed between two sessions of
Head04, the score moved 0.1, as much as one slider moves it.

Usage: uv run scripts/fit_beauty.py <features_dir> [head, e.g. head08]
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from sklearn.linear_model import LinearRegression

from face_tweaker.beauty import load_beauty
from face_tweaker.clip_features import SliderFeatures
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import HEAD_FOLDERS
from face_tweaker.head_features import Head
from face_tweaker.head_features import load_all_heads


@dataclass
class Fit:
    """A head's best setting."""

    head: Head
    sliders: np.ndarray
    score: float
    measured: bool  # True when a clip holds this setting, else the score is predicted
    control: float  # measured score with every slider at 6


def best_fit(head: Head, beauty: LinearRegression) -> Fit:
    """The head's best setting. A head without all endpoint clips knows only
    its control clip, so its best setting is every slider at 6."""

    def measured_score(clip: SliderFeatures) -> float:
        return float(beauty.predict(clip.farl).mean())

    control = measured_score(head.clips[CONTROL])
    if not head.has_all_endpoint_clips():
        return Fit(head, np.array(CONTROL), control, measured=True, control=control)

    settings = np.array(list(head.clips))
    scores = np.array([measured_score(c) for c in head.clips.values()])
    model = LinearRegression().fit(np.hstack([settings, settings**2]), scores)
    best = np.array(CONTROL)
    for s in range(len(best)):
        trials = np.tile(CONTROL, (SLIDER_MAX - SLIDER_MIN + 1, 1))
        trials[:, s] = np.arange(SLIDER_MIN, SLIDER_MAX + 1)
        best[s] = trials[np.argmax(model.predict(np.hstack([trials, trials**2]))), s]

    # When the suggestion was already recorded, its measurement beats the
    # prediction.
    setting = tuple(int(v) for v in best)
    if setting in head.clips:
        return Fit(head, best, measured_score(head.clips[setting]), measured=True, control=control)
    predicted = float(model.predict(np.hstack([best, best**2])[None])[0])
    return Fit(head, best, predicted, measured=False, control=control)


def print_fitted(fit: Fit):
    if fit.measured:
        kind = "measured"
    else:
        kind = "predicted"
    print(f"{fit.head.name}  {fit.score:.3f} {kind}, control {fit.control:.3f}")
    for name, value in zip(SLIDER_NAMES, fit.sliders, strict=True):
        print(f"    {name:<12} {value:2d}")
    print()


def fit_one_head(features: Path, name: str, beauty: LinearRegression):
    """Fit and print the head folder whose name matches, ignoring case."""
    folders = [f for f in features.glob(HEAD_FOLDERS) if f.name.lower() == name.lower()]
    if not folders:
        raise typer.BadParameter(f"no head folder {name} in {features}")
    fit = best_fit(Head.load(folders[0]), beauty)
    if fit.head.has_all_endpoint_clips():
        print_fitted(fit)
    else:
        print(f"{fit.head.name}  {fit.score:.3f} measured with every slider at 6, not fitted")


def main(features: Path, head: Annotated[str | None, typer.Argument()] = None):
    """Rank every head, or with head, such as head08, fit only that head."""
    beauty = load_beauty()
    if head is not None:
        fit_one_head(features, head, beauty)
        return
    heads, ignored = load_all_heads(features)
    fits = [best_fit(head, beauty) for head in heads]
    fits.sort(key=lambda f: f.score, reverse=True)

    print("Fitted heads, every slider recorded at 0 and 12, by beauty at the suggestion:")
    print()
    for fit in fits:
        if fit.head.has_all_endpoint_clips():
            print_fitted(fit)

    print("Heads not fitted, by measured beauty with every slider at 6:")
    for fit in fits:
        if not fit.head.has_all_endpoint_clips():
            print(f"  {fit.head.name}  {fit.score:.3f}")

    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    typer.run(main)
