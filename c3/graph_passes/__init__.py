"""Graph optimisation passes for C3.3."""

from .fusion import FusionPass
from .pipeline import GraphPassPipeline

__all__ = ["FusionPass", "GraphPassPipeline"]
