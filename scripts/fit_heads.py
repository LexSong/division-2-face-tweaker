"""Rank the fitted heads by beauty, or by beauty and likeness to a target
together, and suggest the next clip for each.

A fit for likeness alone gave ugly faces with the wrong head size, because
ArcFace sees only the eyes, nose and mouth. Beauty sees the whole head, but
alone it ignores the target. So with a target, this script maximizes one
score that weighs both:

    score = k * L - (B* - B)**2

L and B are the likeness and beauty that the head's models predict at a
setting. B* is the best predicted beauty over all fitted heads. k weighs
likeness. The penalty grows with the square of the beauty loss, so a small
loss costs almost nothing, and where beauty barely changes, likeness decides.
A larger loss costs more and more. B* is shared by all heads, so the score
also ranks the heads. Beauty above B* is not penalized: an unfitted head's
control clip may measure above it. Without a target, the score is the beauty
penalty alone.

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

A head's clips should come from one session. The head crop also holds the
vest and the background, and when they changed between two sessions of
Head04, beauty moved 0.1, as much as one slider moves it.

Usage: uv run scripts/fit_heads.py <features_dir> [photo_or_folder] [--k 1.0]
"""

from functools import cached_property
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from sklearn.linear_model import LinearRegression

from face_tweaker.beauty import BeautyModel
from face_tweaker.beauty import clip_beauty
from face_tweaker.beauty import load_beauty
from face_tweaker.clip_features import CONTROL
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import Head
from face_tweaker.head_features import Setting
from face_tweaker.head_features import load_all_heads
from face_tweaker.likeness import cosine
from face_tweaker.likeness import target_photos
from face_tweaker.likeness import target_vector
from face_tweaker.slider_model import slider_model

# The weight of likeness when a target is given. A head that scores above 3
# in beauty generally looks fine, so the default lets likeness pull beauty
# down a fair way.
DEFAULT_K = 1.0


def beauty_penalty(beauty: np.ndarray, best_beauty: float) -> np.ndarray:
    """The squared beauty loss below best_beauty, negated, so higher is
    better."""
    return -(np.maximum(best_beauty - beauty, 0) ** 2)


class BeautyOptimizer:
    """Scores the settings of a fitted head by beauty alone, and finds the
    best one. Each method that takes settings takes one row of slider values
    each."""

    def __init__(self, head: Head, beauty: BeautyModel, best_beauty: float):
        self.name = head.name
        self.recorded: list[Setting] = list(head.clips)
        self.beauty_model = beauty
        self.best_beauty = best_beauty

    def beauty(self, settings: np.ndarray) -> np.ndarray:
        return self.beauty_model.regression.predict(settings)

    def score(self, settings: np.ndarray) -> np.ndarray:
        return beauty_penalty(self.beauty(settings), self.best_beauty)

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

    def next_score(self) -> float:
        return float(self.score(np.array([self.best_setting]))[0])

    def summary(self) -> str:
        """The predicted scores at the next clip, and their change over the
        best clip."""
        next, best = self.beauty(np.array([self.best_setting, self.best_recorded]))
        return f"beauty {next:.3f} ({next - best:+.3f})"


class LikenessOptimizer(BeautyOptimizer):
    """Scores the settings of a fitted head by beauty and likeness to a
    target, and finds the best one."""

    def __init__(self, head: Head, beauty: BeautyModel, best_beauty: float, target: np.ndarray, k: float):
        super().__init__(head, beauty, best_beauty)
        self.k = k
        self.target = head.remove_idle_animation(target)
        means = head.remove_idle_animation(np.array([c.arcface_mean for c in head.clips.values()]))
        self.arcface_model = slider_model().fit(np.array(self.recorded), means)

    def likeness(self, settings: np.ndarray) -> np.ndarray:
        vectors = self.arcface_model.predict(settings)
        return vectors @ self.target / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(self.target))

    def score(self, settings: np.ndarray) -> np.ndarray:
        return self.k * self.likeness(settings) + super().score(settings)

    def summary(self) -> str:
        next, best = self.likeness(np.array([self.best_setting, self.best_recorded]))
        return f"{super().summary()}, likeness {next:+.3f} ({next - best:+.3f})"


class ControlBeautyScorer:
    """Scores a head without all endpoint clips by beauty alone, as measured
    on its control clip."""

    def __init__(self, head: Head, beauty: LinearRegression, best_beauty: float):
        self.name = head.name
        self.control = head.clips[CONTROL]
        self.measured_beauty = clip_beauty(self.control, beauty)
        self.best_beauty = best_beauty

    def score(self) -> float:
        return float(beauty_penalty(np.array(self.measured_beauty), self.best_beauty))

    def summary(self) -> str:
        return f"beauty {self.measured_beauty:.3f}"


class ControlLikenessScorer(ControlBeautyScorer):
    """Scores a head without all endpoint clips by beauty and likeness to a
    target, as measured on its control clip."""

    def __init__(self, head: Head, beauty: LinearRegression, best_beauty: float, target: np.ndarray, k: float):
        super().__init__(head, beauty, best_beauty)
        self.k = k
        self.measured_likeness = cosine(
            head.remove_idle_animation(self.control.arcface_mean), head.remove_idle_animation(target)
        )

    def score(self) -> float:
        return self.k * self.measured_likeness + super().score()

    def summary(self) -> str:
        return f"{super().summary()}, likeness {self.measured_likeness:+.3f}"


def main(
    features: Path,
    target: Annotated[Path | None, typer.Argument(help="A photo or a folder of photos of one person.")] = None,
    k: Annotated[
        float | None, typer.Option(help=f"Weight of likeness. Needs a target. \\[default with a target: {DEFAULT_K}]")
    ] = None,
):
    """Rank the fitted heads by beauty, or with a target, by beauty and
    likeness together."""
    if target is None and k is not None:
        raise typer.BadParameter("--k needs a target")

    beauty = load_beauty()
    heads, ignored = load_all_heads(features)
    fitted_heads = [h for h in heads if h.has_all_endpoint_clips()]
    unfitted_heads = [h for h in heads if not h.has_all_endpoint_clips()]
    beauty_models = {h.name: BeautyModel(h, beauty) for h in fitted_heads}
    best_beauty = max(m.predict(m.best_setting) for m in beauty_models.values())

    fitted: list[BeautyOptimizer]
    controls: list[ControlBeautyScorer]
    if target is None:
        print("No target: beauty only")
        fitted = [BeautyOptimizer(h, beauty_models[h.name], best_beauty) for h in fitted_heads]
        controls = [ControlBeautyScorer(h, beauty, best_beauty) for h in unfitted_heads]
    else:
        if k is None:
            k = DEFAULT_K
        photos = target_photos(target)
        print(f"Target: {target}, {len(photos)} photo(s), k {k}")
        vector = target_vector(photos)
        fitted = [LikenessOptimizer(h, beauty_models[h.name], best_beauty, vector, k) for h in fitted_heads]
        controls = [ControlLikenessScorer(h, beauty, best_beauty, vector, k) for h in unfitted_heads]
    fitted.sort(key=lambda h: h.next_score(), reverse=True)
    controls.sort(key=lambda h: h.score(), reverse=True)

    print(f"Best beauty over the fitted heads: {best_beauty:.3f}")
    print()
    print("Fitted heads, predicted at the next clip, with the change over the best clip:")
    print()
    for head in fitted:
        print(f"{head.name}  {head.summary()}")
        print(f"    {'':<12} next  best")
        for slider, next_value, best_value in zip(SLIDER_NAMES, head.best_setting, head.best_recorded, strict=True):
            print(f"    {slider:<12} {next_value:4d}  {best_value:4d}")
        print()

    print("Heads not fitted, measured with every slider at 6:")
    for head in controls:
        print(f"  {head.name}  {head.summary()}")
    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    typer.run(main)
