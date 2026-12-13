"""Data acquisition and cleaning for the three sports."""

from .boxing import load_boxing
from .f1 import load_f1
from .worldcup import load_worldcup

__all__ = ["load_boxing", "load_f1", "load_worldcup"]
