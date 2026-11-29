"""Evaluation harness: synthetic unlabeling with ground truth, and labeling metrics."""

from openmotionlabel.eval.metrics import LabelingMetrics, evaluate, map_labels, predicted_from_state
from openmotionlabel.eval.synth import (
    GHOST_NAMES,
    GT_BACKGROUND,
    GT_DUPLICATE,
    GT_MISSING,
    GT_NEAR_GHOST,
    GT_ONBODY_EXTRA,
    SynthConfig,
    SynthResult,
    load_truth,
    unlabel,
)

__all__ = [
    "GHOST_NAMES",
    "GT_BACKGROUND",
    "GT_DUPLICATE",
    "GT_MISSING",
    "GT_NEAR_GHOST",
    "GT_ONBODY_EXTRA",
    "LabelingMetrics",
    "SynthConfig",
    "SynthResult",
    "evaluate",
    "load_truth",
    "map_labels",
    "predicted_from_state",
    "unlabel",
]
