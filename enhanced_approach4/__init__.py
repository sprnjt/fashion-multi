"""
Enhanced Approach 4: VLM-based Fashion Retrieval with
- Caption Chunking & Entity Extraction
- Hierarchical Indexing
- Inverted Index for Keywords
- Two-Stage Retrieval
- Semantic Caching
"""

from .caption_processor import CaptionProcessor
from .keyword_index import KeywordIndex
from .caption_cache import CaptionCache
from .search_engine_vlm_enhanced import EnhancedVLMSearchEngine

__all__ = [
    'CaptionProcessor',
    'KeywordIndex',
    'CaptionCache',
    'EnhancedVLMSearchEngine'
]
