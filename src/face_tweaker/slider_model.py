"""The per-head model of a clip's features as a function of the sliders.

Each slider acts as a quadratic curve, and the sliders add up. The endpoint
clips record each slider at only 0, 6 and 12, and three points fix a
quadratic exactly. So a more flexible curve needs clips at other values of
the same slider first.
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from face_tweaker.division2_sliders import SLIDER_MAX
from face_tweaker.division2_sliders import SLIDER_MIN
from face_tweaker.division2_sliders import SLIDER_NAMES


def slider_model() -> Pipeline:
    """An unfitted model that takes settings, one row of slider values each.

    A degree-2 spline with knots only at the ends of the slider range is one
    quadratic per slider. Its basis values lie in 0-1, so the sliders need
    no scaling. The knots are fixed at the slider range, so the basis does
    not depend on which clips a head has.
    """
    knots = np.array([[SLIDER_MIN] * len(SLIDER_NAMES), [SLIDER_MAX] * len(SLIDER_NAMES)], dtype=float)
    return make_pipeline(
        # The stubs allow only a string for knots, but scikit-learn takes an
        # array of knot positions too.
        SplineTransformer(degree=2, knots=knots, include_bias=False),  # pyright: ignore[reportArgumentType]
        LinearRegression(),
    )
