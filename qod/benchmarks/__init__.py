"""Example models for :mod:`qod`.

``qod.benchmarks.cable``: the tensioned-cable benchmark of Section 3 of the paper.
"""
from . import cable
from .cable import CableBenchmark, CableConfig

__all__ = ["cable", "CableBenchmark", "CableConfig"]
