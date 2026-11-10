"""Project-wide exceptions.

One module, so the I/O layer, the measurement layer and the backend share exception
types without importing each other.
"""

from __future__ import annotations


class LungScopeError(Exception):
    """Base class for every error this project raises deliberately."""


class ScanIOError(LungScopeError):
    """Base class for problems reading a scan."""


class UnsupportedInput(ScanIOError):
    """The path is not a DICOM series, a DICOM archive, or a MetaImage file pair."""


class BadGeometry(ScanIOError):
    """The slices do not form a consistent volume.

    Raised for irregular slice spacing, duplicate slice positions, a missing slice in
    the middle of a series, or an affine that cannot be inverted.
    """


class ScanReadError(ScanIOError):
    """A file was recognised as a scan but could not be decoded."""
