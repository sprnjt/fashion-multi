# Approach 4: VLM-based Fashion Retrieval
# Uses OpenGVLab/InternVL3-1B for caption generation

from .caption_generator import CaptionGenerator
from .index_builder import VLMIndexBuilder
from .search_engine import VLMSearchEngine

__all__ = ["CaptionGenerator", "VLMIndexBuilder", "VLMSearchEngine"]
