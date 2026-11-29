"""Automatic labeling: static templates, consensus clouds and template fitting."""

from openmotionlabel.labeling.consensus import Consensus, build_consensus
from openmotionlabel.labeling.static_fit import FitOptions, StaticFit, fit_static
from openmotionlabel.labeling.static_label import StaticResult, autolabel_static
from openmotionlabel.labeling.template import (
    StaticTemplate,
    default_template,
    learn_template,
    load_template,
    template_dir,
)

__all__ = [
    "Consensus",
    "FitOptions",
    "StaticFit",
    "StaticResult",
    "StaticTemplate",
    "autolabel_static",
    "build_consensus",
    "default_template",
    "fit_static",
    "learn_template",
    "load_template",
    "template_dir",
]
