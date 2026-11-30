"""Train a beauty score: a linear regression from FaRL's head embedding to the
SCUT-FBP5500 rating.

SCUT-FBP5500 holds 5,500 photos of faces, each rated 1-5 by 60 raters. This
reads the Hugging Face mirror MnLgt/scut-fbp5500, which keeps the dataset's
own split: 3,300 photos to train and 2,200 to test. Download it with
    hf download MnLgt/scut-fbp5500 --repo-type dataset --local-dir data/scut

A fit on the train photos reports how well the score predicts the test
photos' rating. The saved model is then fitted on all photos.

Usage: uv run scripts/train_beauty.py
Writes data/models/beauty.npz.
"""

from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq
from bareface.analysis import FaceAnalyzer
from sklearn.linear_model import LinearRegression

from face_tweaker.beauty import BEAUTY_MODEL_PATH
from face_tweaker.beauty import save_beauty
from face_tweaker.farl import FaRL
from face_tweaker.farl import crop_head

SCUT = Path("data/scut/data")

# SCRFD misses half the SCUT faces, because they fill the photo. A border of
# this share of the photo's side on each edge brings the face down to a size
# it finds.
DETECT_BORDER = 0.5

BATCH = 64


def load_split(name: str, analyzer: FaceAnalyzer, farl: FaRL) -> tuple[np.ndarray, np.ndarray]:
    """FaRL embeddings and ratings of one split's photos. A photo without a
    face is reported and left out."""
    rows = pq.read_table(SCUT / f"{name}-00000-of-00001.parquet").to_pylist()
    crops = []
    ratings = []
    for row in rows:
        image = cv2.imdecode(np.frombuffer(row["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"cannot decode {row['image_name']}")
        border = round(DETECT_BORDER * max(image.shape[:2]))
        padded = cv2.copyMakeBorder(image, border, border, border, border, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        faces = analyzer.analyze(padded)
        if not faces:
            print(f"no face in {row['image_name']}")
            continue
        x1, y1, x2, y2 = faces[0].box
        crops.append(crop_head(image, (x1 - border, y1 - border, x2 - border, y2 - border)))
        ratings.append(row["beauty_score"])
    embeddings = np.concatenate([farl.embed(crops[i : i + BATCH]) for i in range(0, len(crops), BATCH)])
    print(f"{name}: {len(crops)} of {len(rows)} photos")
    return embeddings.astype(np.float64), np.array(ratings, np.float64)


def main():
    analyzer = FaceAnalyzer()
    farl = FaRL()
    X_train, y_train = load_split("train", analyzer, farl)
    X_test, y_test = load_split("test", analyzer, farl)

    predicted = LinearRegression().fit(X_train, y_train).predict(X_test)
    pearson = np.corrcoef(predicted, y_test)[0, 1]
    mae = np.mean(np.abs(predicted - y_test))
    rmse = np.sqrt(np.mean((predicted - y_test) ** 2))
    print(f"test: Pearson {pearson:.3f}, MAE {mae:.3f}, RMSE {rmse:.3f}, rating spread (std) {y_test.std():.3f}")

    save_beauty(LinearRegression().fit(np.concatenate([X_train, X_test]), np.concatenate([y_train, y_test])))
    print(f"wrote {BEAUTY_MODEL_PATH}")


if __name__ == "__main__":
    main()
