"""Independent multi-source 3D discovery adapters (DISCOVERY ONLY)."""

from .base import SourceAdapter
from .morphomuseum import MorphoMuseuMAdapter
from .morphosource import MorphoSourceAdapter
from .sketchfab import SketchfabAdapter
from .smithsonian import Smithsonian3DAdapter

__all__ = [
    "SourceAdapter",
    "SketchfabAdapter",
    "MorphoSourceAdapter",
    "Smithsonian3DAdapter",
    "MorphoMuseuMAdapter",
]
