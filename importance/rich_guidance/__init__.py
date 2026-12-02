"""Standalone rich-guidance interfaces for downstream mesh-processing consumers.

This package adapts existing importance outputs without changing the established
feature-extraction, lifting, fusion, or simplification implementations.
"""

from importance.rich_guidance.adapters import build_rich_guidance
from importance.rich_guidance.export import export_rich_guidance
from importance.rich_guidance.types import (
    EdgeGuidance,
    RichGuidancePackage,
    TopologyConstraints,
)

__all__ = [
    "build_rich_guidance",
    "export_rich_guidance",
    "EdgeGuidance",
    "RichGuidancePackage",
    "TopologyConstraints",
]
