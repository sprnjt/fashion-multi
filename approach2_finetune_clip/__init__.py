"""
Approach 2: Fine-tuned Fashion CLIP (ViT-L/14)

Fine-tuned CLIP model for fashion image retrieval with enhanced understanding of:
- 20 Colors (neutral, vibrant, pastel, monochrome)
- 16 Clothing Types (formal, casual, outerwear)
- 20 Environments (office, urban, nature, home)

Usage:
    from approach2_finetune_clip import FineTunedFashionSearchEngine
    
    engine = FineTunedFashionSearchEngine()
    engine.index_images("./fashion-data")
    results = engine.search("crimson red blazer")
"""

from .search_engine import FineTunedFashionSearchEngine, create_search_engine
from .config import (
    ModelConfig,
    InferenceConfig,
    FashionAttributes,
    get_default_config
)

__all__ = [
    "FineTunedFashionSearchEngine",
    "create_search_engine",
    "ModelConfig",
    "InferenceConfig",
    "FashionAttributes",
    "get_default_config",
]
