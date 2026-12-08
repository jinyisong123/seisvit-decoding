"""Amplitude transforms and section geometry used by the two benchmarks."""
from dataclasses import dataclass

import cv2
import numpy as np
import torch


PARIHAKA_RANGE = (-5195.5, 5137.2)
CANVAS = {"parihaka": (1006, 782), "f3": (256, 704)}
CLASS_NAMES = {
    "parihaka": ("Basement / Other", "Slope Mudstone A", "MTD", "Slope Mudstone B",
                 "Slope Valley", "Submarine Canyon"),
    "f3": ("Upper North Sea", "Middle North Sea", "Lower North Sea", "Rijnland/Chalk",
           "Scruff", "Zechstein"),
}


@dataclass(frozen=True)
class AmplitudeTransform:
    minimum: float
    maximum: float

    def __call__(self, image):
        x = torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0)
        scaled = 2 * (x - self.minimum) / (self.maximum - self.minimum + 1e-8) - 1
        return scaled.repeat(3, 1, 1)


def pad_section(image, target_shape):
    """Return the reflected canvas and (top, bottom, left, right) padding."""
    h, w = image.shape
    dh, dw = max(0, target_shape[0] - h), max(0, target_shape[1] - w)
    top, left = dh // 2, dw // 2
    pads = (top, dh - top, left, dw - left)
    return cv2.copyMakeBorder(image, *pads, borderType=cv2.BORDER_REFLECT_101), pads
