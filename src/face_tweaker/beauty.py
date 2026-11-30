"""The beauty score: the SCUT-FBP5500 rating, 1 to 5, predicted from FaRL's
head embedding by a linear regression. scripts/train_beauty.py trains it.

A ridge penalty did not help: 5,500 photos are many for 512 features.
"""

from pathlib import Path

import numpy as np
from sklearn.linear_model import LinearRegression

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
