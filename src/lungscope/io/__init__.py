"""Input handling: scan loading and the only voxel/world conversion in the project.

Conventions (``ARCHITECTURE.md`` §4), fixed because mistakes here are silent:

* arrays are ``(Z, Y, X)``, dtype ``int16``, values in HU;
* physical points are ``(x, y, z)`` in millimetres, DICOM LPS;
* :func:`lungscope.io.geometry.voxel_to_world` and
  :func:`lungscope.io.geometry.world_to_voxel` are the only functions that combine
  spacing, origin and direction.
"""

from __future__ import annotations

from lungscope.errors import BadGeometry, UnsupportedInput

__all__ = ["BadGeometry", "UnsupportedInput"]
