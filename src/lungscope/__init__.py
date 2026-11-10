"""LungScope: 3D lung-nodule detection, segmentation and characterisation.

Public entry points are added as steps land. Import ``lungscope.settings`` to read
configuration; never read ``.env`` or environment variables directly elsewhere.
"""

from __future__ import annotations

__all__ = ["__version__", "get_settings"]

__version__ = "0.1.0"


def __getattr__(name: str):
    """Lazily expose ``get_settings`` without importing pydantic at package import."""
    if name == "get_settings":
        from lungscope.settings import get_settings

        return get_settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
