import os

__root_dir__ = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

from .egmof import EGMOF
from .utils import (
    download_all,
    download_desc2mof,
    download_mof2desc,
    download_prop2desc,
    download_rf,
)

__all__ = [
    "EGMOF",
    "__root_dir__",
    "download_all",
    "download_desc2mof",
    "download_mof2desc",
    "download_prop2desc",
    "download_rf",
]
