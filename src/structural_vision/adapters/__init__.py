"""Input adapters that turn heterogeneous payloads into observations."""

from .auto import observe_payload
from .bytes import BytesAdapter
from .html import HTMLAdapter
from .image import ImageAdapter
from .json_data import JSONAdapter
from .table import TableAdapter
from .text import TextAdapter

__all__ = [
    "BytesAdapter",
    "HTMLAdapter",
    "ImageAdapter",
    "JSONAdapter",
    "TableAdapter",
    "TextAdapter",
    "observe_payload",
]
