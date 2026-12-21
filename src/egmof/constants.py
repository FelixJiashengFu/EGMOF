from __future__ import annotations

import os
import sysconfig

from .paths import resolve_checkpoint_path

__egmof_dir__ = os.path.dirname(os.path.abspath(__file__))
__src_dir__ = os.path.dirname(__egmof_dir__)
__root_dir__ = os.path.dirname(__src_dir__)
__desc2mof_dir__ = os.path.join(__egmof_dir__, "desc2mof")
_config_dir = os.path.join(__root_dir__, "config")
if not os.path.isfile(os.path.join(_config_dir, "desc2mof_training_config.yaml")):
    _config_dir = os.path.join(sysconfig.get_path("data"), "share", "egmof", "config")

DEFAULT_DESC2MOF_CKPT = str(
    resolve_checkpoint_path(os.path.join("desc2mof", "desc2mof_best.ckpt"))
)
DEFAULT_MOF2DESC_CKPT = str(
    resolve_checkpoint_path(os.path.join("mof2desc", "mof2desc_best.ckpt"))
)
DEFAULT_PROP2DESC_CONFIG = os.path.join(
    _config_dir, "prop2desc_training_config.yaml"
)
DEFAULT_DESC2MOF_CONFIG = os.path.join(
    _config_dir, "desc2mof_training_config.yaml"
)
DEFAULT_MOF2DESC_CONFIG = os.path.join(
    _config_dir, "mof2desc_training_config.yaml"
)
DEFAULT_DESC2MOF_MEAN = os.path.join(__desc2mof_dir__, "data", "mean_all.csv")
DEFAULT_DESC2MOF_STD = os.path.join(__desc2mof_dir__, "data", "std_all.csv")
DEFAULT_DESC2MOF_FEATURE_NAME = os.path.join(
    __desc2mof_dir__, "data", "feature_name.txt"
)
