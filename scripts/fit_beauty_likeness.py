"""Rank the fitted heads by beauty and likeness to a target together, and
suggest the next clip for each.

A fit for likeness alone gave ugly faces with the wrong head size, because
ArcFace sees only the eyes, nose and mouth. Beauty sees the whole head, but
alone it ignores the target. So this script maximizes one score that weighs
both:

    score = k * L - (B* - B)**2

L and B are the likeness and beauty that the head's models predict at a
setting. B* is the best predicted beauty over all fitted heads. k weighs
likeness. At k = 0 the score is beauty alone, which is the default, because
likeness alone is not a good target. The penalty grows with the square of the
beauty loss, so a small loss costs almost nothing, and where beauty barely
changes, likeness decides. A larger loss costs more and more. B* is shared by
all heads, so the score also ranks the heads. Beauty above B* is not
penalized: an unfitted head's control clip may measure above it.

src/face_tweaker/beauty.py and src/face_tweaker/likeness.py say how beauty
and likeness are measured, and src/face_tweaker/slider_model.py how each is
fitted on a head's clips. Only a head with all endpoint clips is fitted. A
head without them is scored by its measured control clip, every slider at 6.

A fitted head's best clip is the recorded setting with the highest score.
Each fitted head prints the predicted beauty and likeness at the next clip,
and their change over the best clip. The score only orders the heads.

The search starts at the head's best beauty and sets one slider at a time to
its best value, until no slider changes. The suggestion often moves sliders
to 0 or 12, where the beauty model has overpredicted before. So record it as
a clip before trusting it.

Usage: uv run scripts/fit_beauty_likeness.py <features_dir> <photo_or_folder> [--k 0.5]
"""

from functools import cached_property
from pathlib import Path
from typing import Annotated

import numpy as np
import typer

from face_tweaker.beauty import BeautyModel
from face_tweaker.beauty import clip_beauty
from face_tweaker.beauty import load_beauty
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import Head
from face_tweaker.head_features import Setting
from face_tweaker.head_features import load_all_heads
from face_tweaker.likeness import cosine
from face_tweaker.likeness import idle_animation_axes
from face_tweaker.likeness import remove_axes
from face_tweaker.likeness import target_photos
from face_tweaker.likeness import target_vector
from face_tweaker.slider_model import slider_model


def joint_score(likeness: np.ndarray, beauty: np.ndarray, best_beauty: float, k: float) -> np.ndarray:
    loss = np.maximum(best_beauty - beauty, 0)
    return k * likeness - loss**2


class TargetModel:
    """Beauty, likeness and their joint score as functions of one head's
    sliders. Each method takes settings, one row of slider values each."""

    def __init__(self, head: Head, beauty: BeautyModel, target: np.ndarray, best_beauty: float, k: float):
        self.recorded: list[Setting] = list(head.clips)
        self.beauty_model = beauty
        self.best_beauty = best_beauty
        self.k = k
        axes = idle_animation_axes(head.clips[CONTROL])
        self.target = remove_axes(target, axes)
        means = remove_axes(np.array([c.arcface.mean(0) for c in head.clips.values()]), axes)
        self.arcface_model = slider_model().fit(np.array(self.recorded), means)

    def beauty(self, settings: np.ndarray) -> np.ndarray:
        return self.beauty_model.regression.predict(settings)

    def likeness(self, settings: np.ndarray) -> np.ndarray:
        vectors = self.arcface_model.predict(settings)
        return vectors @ self.target / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(self.target))

    def score(self, settings: np.ndarray) -> np.ndarray:
        return joint_score(self.likeness(settings), self.beauty(settings), self.best_beauty, self.k)

    @cached_property
    def best_recorded(self) -> Setting:
        """The recorded setting with the highest score."""
        return self.recorded[int(np.argmax(self.score(np.array(self.recorded))))]

    @cached_property
    def best_setting(self) -> Setting:
        """The setting with the highest score that the search finds."""
        best = np.array(self.beauty_model.best_setting)
        best_score = self.score(best[None])[0]
        changed = True
        while changed:
            changed = False
            for s in range(len(best)):
                trials = np.tile(best, (SLIDER_MAX - SLIDER_MIN + 1, 1))
                trials[:, s] = np.arange(SLIDER_MIN, SLIDER_MAX + 1)
                scores = self.score(trials)
                if scores.max() > best_score + 1e-9:
                    best = trials[int(np.argmax(scores))]
                    best_score = scores.max()
                    changed = True
        return tuple(int(v) for v in best)


def main(
    features: Path,
    target: Path,
    k: Annotated[float, typer.Option(help="Weight of likeness. 0 fits beauty alone.")] = 0.0,
):
    """Rank the fitted heads for the target, a photo or a folder of photos of
    one person."""
    photos = target_photos(target)
    print(f"Target: {target}, {len(photos)} photo(s)")
    target_features = target_vector(photos)

    beauty = load_beauty()
    heads, ignored = load_all_heads(features)
    fitted = [h for h in heads if h.has_all_endpoint_clips()]
    beauty_models = {h.name: BeautyModel(h, beauty) for h in fitted}
    best_beauty = max(m.predict(m.best_setting) for m in beauty_models.values())
    models = [(h.name, TargetModel(h, beauty_models[h.name], target_features, best_beauty, k)) for h in fitted]
    models.sort(key=lambda pair: pair[1].score(np.array([pair[1].best_setting]))[0], reverse=True)

    print(f"Best beauty over the fitted heads: {best_beauty:.3f}, k {k}")
    print()
    print("Fitted heads, predicted at the next clip, with the change over the best clip:")
    print()
    for name, model in models:
        settings = np.array([model.best_setting, model.best_recorded])
        beauty_next, beauty_best = model.beauty(settings)
        likeness_next, likeness_best = model.likeness(settings)
        print(
            f"{name}  beauty {beauty_next:.3f} ({beauty_next - beauty_best:+.3f}), "
            f"likeness {likeness_next:+.3f} ({likeness_next - likeness_best:+.3f})"
        )
        print(f"    {'':<12} next  best")
        for slider, next_value, best_value in zip(SLIDER_NAMES, model.best_setting, model.best_recorded, strict=True):
            print(f"    {slider:<12} {next_value:4d}  {best_value:4d}")
        print()

    unfitted = []
    for h in heads:
        if h.has_all_endpoint_clips():
            continue
        control = h.clips[CONTROL]
        axes = idle_animation_axes(control)
        likeness = cosine(remove_axes(control.arcface.mean(0), axes), remove_axes(target_features, axes))
        measured = clip_beauty(control, beauty)
        score = float(joint_score(np.array(likeness), np.array(measured), best_beauty, k))
        unfitted.append((score, h.name, measured, likeness))
    unfitted.sort(reverse=True)
    print("Heads not fitted, measured with every slider at 6:")
    for score, name, measured, likeness in unfitted:
        print(f"  {name}  beauty {measured:.3f}, likeness {likeness:+.3f}")
    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    typer.run(main)
