"""Component-wise Matched Dice, adapted from the paper's component_scores and macro reducers."""
import csv
from pathlib import Path

import cv2
import numpy as np


CLASSES = {"parihaka": (2, 4, 5), "f3": (4, 5)}
BINS = ("Near", "Inter", "Large")


def _components(mask):
    return cv2.connectedComponentsWithStats(np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8)


def component_scores(gt, pred, class_id):
    """Yield (GT area, best same-class Dice) for each 8-connected GT body larger than 16."""
    n_gt, g, gs, _ = _components(gt == class_id)
    if n_gt == 1:
        return
    n_pred, p, ps, _ = _components((gt != 255) & (pred == class_id))
    overlap = (g > 0) & (p > 0)
    pairs, intersections = np.unique(g[overlap].astype(np.int64) * n_pred + p[overlap], return_counts=True)
    gt_ids, pred_ids = np.divmod(pairs, n_pred)
    best = np.zeros(n_gt, dtype=np.float64)
    areas = gs[:, cv2.CC_STAT_AREA]
    dice = 2.0 * intersections / (areas[gt_ids].astype(np.int64) + ps[pred_ids, cv2.CC_STAT_AREA])
    np.maximum.at(best, gt_ids, dice)
    for gid in range(1, n_gt):
        if areas[gid] > 16:
            yield int(areas[gid]), float(best[gid])


class ComponentDice:
    def __init__(self, dataset):
        self.classes = CLASSES[dataset]
        self.scores = {(c, b): [] for c in self.classes for b in BINS}

    def update(self, gt, pred):
        gt, pred = np.asarray(gt), np.asarray(pred)
        if gt.ndim != 2 or gt.shape != pred.shape:
            raise ValueError("CMD requires equal 2-D label and prediction arrays")
        if not all(np.issubdtype(a.dtype, np.integer) for a in (gt, pred)):
            raise ValueError("CMD expects integer class IDs")
        if np.any((gt != 255) & ((gt < 0) | (gt > 5))) or np.any((pred < 0) | (pred > 5)):
            raise ValueError("Class IDs must be 0–5 with 255 reserved for ignored ground truth")
        for c in self.classes:
            for area, dice in component_scores(gt, pred, c):
                regime = "Near" if area <= 256 else "Inter" if area <= 4096 else "Large"
                self.scores[c, regime].append(dice)

    def merge(self, other):
        if self.classes != other.classes:
            raise ValueError("CMD class sets differ")
        for key in self.scores:
            self.scores[key].extend(other.scores[key])

    def macro(self):
        values = {}
        for b in BINS:
            groups = [self.scores[c, b] for c in self.classes]
            values[b] = float(np.mean([np.mean(g) for g in groups])) if all(groups) else None
        return values

    def write_csv(self, path, split):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        header = not path.exists() or path.stat().st_size == 0
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            if header:
                writer.writerow(("split", "area_group", "class_id", "n_gt_components", "CMD"))
            for b, macro in self.macro().items():
                for c in self.classes:
                    group = self.scores[c, b]
                    writer.writerow((split, b, c, len(group), np.mean(group) if group else "NA"))
                writer.writerow((split, b, "macro", sum(len(self.scores[c, b]) for c in self.classes),
                                 macro if macro is not None else "NA"))
