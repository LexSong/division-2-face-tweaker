"""Rank the fitted heads by beauty and likeness to a target together, and
suggest the next clip for each.

A fit for likeness alone gave ugly faces with the wrong head size, because
ArcFace sees only the eyes, nose and mouth. Beauty sees the whole head, but
alone it ignores the target. So this script maximizes one score that weighs
both:

    score = L / LIKENESS_SCATTER - 1/2 * ((B* - B) / (K * BEAUTY_SCATTER))**2

L and B are the likeness and beauty that the head's models predict at a
setting. B* is the best predicted beauty over all fitted heads. The first
term counts likeness in units of its clip scatter. The second is the log of a
normal distribution around B*, with K times the beauty clip scatter as its
width. A beauty loss well below that width costs almost nothing, so where
beauty barely changes, likeness decides. A larger loss costs more and more.
B* is shared by all heads, so the score also ranks the heads.

src/face_tweaker/beauty.py and src/face_tweaker/likeness.py say how beauty
and likeness are measured, and src/face_tweaker/slider_model.py how each is
fitted on a head's clips. Only a head with all endpoint clips is fitted.

The search starts at the head's best beauty and sets one slider at a time to
its best value, until no slider changes. The suggestion often moves sliders
to 0 or 12, where the beauty model has overpredicted before. So record it as
a clip before trusting it.

Usage: uv run scripts/fit_beauty_likeness.py <features_dir> <photo_or_folder>
"""

from functools import cached_property
from pathlib import Path

import numpy as np
import typer

from face_tweaker.beauty import BeautyModel
from face_tweaker.beauty import load_beauty
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES
from face_tweaker.head_features import CONTROL
from face_tweaker.head_features import Head
from face_tweaker.head_features import Setting
from face_tweaker.head_features import load_all_heads
from face_tweaker.likeness import idle_animation_axes
from face_tweaker.likeness import remove_axes
from face_tweaker.likeness import target_photos
from face_tweaker.likeness import target_vector
from face_tweaker.slider_model import slider_model

# How far clips scatter around the per-head fits, pooled over the 7 fitted
# heads on 2026-12-01. They are fixed, so that K means the same on every run.
BEAUTY_SCATTER = 0.048
LIKENESS_SCATTER = 0.011

# A beauty loss of K * BEAUTY_SCATTER costs half a LIKENESS_SCATTER of
# likeness. At 0.5 the heads gave up 0.02-0.06 of beauty for target 004.
K = 0.5


class TargetModel:
    """Beauty, likeness and their joint score as functions of one head's
    sliders. Each method takes settings, one row of slider values each."""

    def __init__(self, head: Head, beauty: BeautyModel, target: np.ndarray, best_beauty: float):
        self.recorded: list[Setting] = list(head.clips)
        self.beauty_model = beauty
        self.best_beauty = best_beauty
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
        loss = (self.best_beauty - self.beauty(settings)) / (K * BEAUTY_SCATTER)
        return self.likeness(settings) / LIKENESS_SCATTER - 0.5 * loss**2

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


def main(features: Path, target: Path):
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
    models = [(h.name, TargetModel(h, beauty_models[h.name], target_features, best_beauty)) for h in fitted]
    models.sort(key=lambda pair: pair[1].score(np.array([pair[1].best_setting]))[0], reverse=True)

    print(f"Best beauty over the fitted heads: {best_beauty:.3f}")
    print()
    for name, model in models:
        next = np.array([model.best_setting])
        print(
            f"{name}  score {model.score(next)[0]:.2f}: "
            f"beauty {model.beauty(next)[0]:.3f}, likeness {model.likeness(next)[0]:+.3f}"
        )
        print(f"    {'':<12} next  best")
        for slider, next_value, best_value in zip(SLIDER_NAMES, model.best_setting, model.best_recorded, strict=True):
            print(f"    {slider:<12} {next_value:4d}  {best_value:4d}")
        print()

    unfitted = [h.name for h in heads if not h.has_all_endpoint_clips()]
    print(f"Not fitted, without all endpoint clips: {', '.join(unfitted)}")
    if ignored:
        print()
        print("Ignored:")
        for name, error in ignored:
            print(f"  {name}: {error}")


if __name__ == "__main__":
    typer.run(main)
