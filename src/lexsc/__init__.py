"""LexSC: cited, abstaining RAG over Indian Supreme Court judgments.

Deliberately minimal: importing the package must have no side effects
(no config loading, no logging setup, no model/DB connections). Import what
you need explicitly, e.g. ``from lexsc.config import settings``.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    # Single source of truth: the version in pyproject.toml, read from the
    # installed package metadata (works because we use an editable install).
    __version__ = version("lexsc")
except PackageNotFoundError:  # running from source without installing
    __version__ = "0.0.0+unknown"

__all__ = ["__version__"]
