"""Data acquisition and cleaning for the four sports."""

from .boxing import load_boxing
from .f1 import load_f1
from .mma import load_mma
from .worldcup import load_worldcup

__all__ = ["load_boxing", "load_f1", "load_mma", "load_worldcup"]
