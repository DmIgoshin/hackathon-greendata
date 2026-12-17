"""Первый слой пайплайна детекции ПДн: тип файла, текстовый слой PDF или OCR, текст с координатами."""
from .api import extract
from .assemble import entity_boxes
from .detect import detect_type

__all__ = ["extract", "entity_boxes", "detect_type"]
__version__ = "0.1.0"
