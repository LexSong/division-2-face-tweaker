"""FaRL's image embedding of the whole head.

FaRL is OpenAI's CLIP ViT-B/16, trained further on 20 million face images from
LAION. Its checkpoint also holds the parts of its masked-image training, which
the image embedding does not use.

ArcFace scales its crop to the eyes, nose and mouth, so it cannot see how the
inner face sits in the head. This crop holds the whole head instead.
"""

import logging
from pathlib import Path

import cv2
import numpy as np
import open_clip
import torch
from numpy.typing import NDArray

WEIGHTS = Path("data/models/FaRL-Base-Patch16-LAIONFace20M-ep64.pth")

# The head crop is a square this many times the longer side of SCRFD's face box,
# around the box's centre. SCUT-FBP5500 photos, which train the beauty score,
# are cropped at about 1.5 times (1.38-1.67 for 90% of them). A wider crop
# would need padding that the score never saw.
HEAD_SCALE = 1.5

# CLIP's input size and the normalization it was trained with.
SIZE = 224
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)


def crop_head(image: NDArray, box: tuple[float, float, float, float]) -> NDArray:
    """The SIZE x SIZE head crop around a face box (x1, y1, x2, y2). Where the
    square leaves the image, it repeats the edge pixels."""
    x1, y1, x2, y2 = box
    side = round(HEAD_SCALE * max(x2 - x1, y2 - y1))
    left = round((x1 + x2 - side) / 2)
    top = round((y1 + y2 - side) / 2)
    padded = cv2.copyMakeBorder(image, side, side, side, side, cv2.BORDER_REPLICATE)
    crop = padded[top + side : top + 2 * side, left + side : left + 2 * side]
    return cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


class FaRL:
    def __init__(self, device: str = "cuda"):
        # open_clip warns that the model starts random, because FaRL is not one
        # of its named weights. The weights load below, and a missing one raises.
        factory_logger = logging.getLogger("open_clip.factory")
        level = factory_logger.level
        factory_logger.setLevel(logging.ERROR)
        try:
            model = open_clip.create_model("ViT-B-16", force_quick_gelu=True)
        finally:
            factory_logger.setLevel(level)
        state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["state_dict"]
        missing, _ = model.load_state_dict(state, strict=False)
        if missing:
            raise RuntimeError(f"FaRL weights lack {missing}")
        self.device = device
        visual = model.visual
        assert isinstance(visual, torch.nn.Module)
        self.visual = visual.to(device).eval()

    @torch.inference_mode()
    def embed(self, crops: list[NDArray]) -> NDArray:
        """L2-normalized embeddings, one row per BGR crop from crop_head."""
        rgb = np.stack(crops)[..., ::-1].astype(np.float32) / 255
        batch = torch.from_numpy((rgb - MEAN) / STD).permute(0, 3, 1, 2).to(self.device)
        features = self.visual(batch)
        return torch.nn.functional.normalize(features, dim=1).cpu().numpy()
