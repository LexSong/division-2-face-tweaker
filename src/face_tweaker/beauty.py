"""The beauty score: the SCUT-FBP5500 rating, 1 to 5, predicted from FaRL's
head embedding by a linear regression. scripts/train_beauty.py trains it.

A ridge penalty did not help: 5,500 photos are many for 512 features.
"""

from functools import cached_property
from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

from face_tweaker.clip_features import CONTROL
from face_tweaker.clip_features import SliderFeatures
from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.head_features import Head
from face_tweaker.head_features import Setting
from face_tweaker.slider_model import slider_model

BEAUTY_MODEL_PATH = Path("data/models/beauty.npz")


def save_beauty(model: LinearRegression):
    BEAUTY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez(BEAUTY_MODEL_PATH, coef=model.coef_, intercept=model.intercept_)


def load_beauty() -> LinearRegression:
    saved = np.load(BEAUTY_MODEL_PATH)
    model = LinearRegression()
    model.coef_ = saved["coef"]
    model.intercept_ = float(saved["intercept"])
    return model


def clip_beauty(clip: SliderFeatures, beauty: LinearRegression) -> float:
    """A clip's beauty score: the mean score of its good frames. The model is
    linear, so that is the score of their mean FaRL."""
    return float(beauty.predict(clip.farl_mean[None])[0])


class BeautyModel:
    """Beauty as a function of the sliders, fitted on the clips of one head
    that has all endpoint clips."""

    def __init__(self, head: Head, beauty: LinearRegression):
        self.recorded: list[Setting] = list(head.clips)
        scores = [clip_beauty(c, beauty) for c in head.clips.values()]
        self.regression = slider_model().fit(np.array(self.recorded), scores)

    def predict(self, setting: Setting) -> float:
        return float(self.regression.predict(np.array([setting]))[0])

    @cached_property
    def best_recorded(self) -> Setting:
        """The recorded setting that the model rates highest."""
        return max(self.recorded, key=self.predict)

    @cached_property
    def best_setting(self) -> Setting:
        """The setting that the model rates highest. The sliders add up, so
        each slider's best value is found on its own."""
        best = []
        for s in range(len(CONTROL)):
            trials = np.tile(CONTROL, (SLIDER_MAX - SLIDER_MIN + 1, 1))
            trials[:, s] = np.arange(SLIDER_MIN, SLIDER_MAX + 1)
            best.append(int(np.argmax(self.regression.predict(trials))) + SLIDER_MIN)
        return tuple(best)
