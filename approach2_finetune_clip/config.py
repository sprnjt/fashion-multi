"""
Configuration settings for Fine-tuned Fashion CLIP (ViT-L/14).

This configuration is designed to work with the fine-tuned CLIP ViT-L/14 model
trained on fashion data with colors, clothing types, and environments.
"""
from dataclasses import dataclass, field
from typing import List, Optional
from pathlib import Path


@dataclass
class ModelConfig:
    """Model configuration - Updated for fine-tuned ViT-L/14."""
    
    # Default to fine-tuned model in best_model folder
    clip_model_name: str = "openai/clip-vit-large-patch14"
    
    # Path to fine-tuned model (relative to this folder)
    finetuned_model_path: str = "./best_model"
    
    # Embedding dimension for ViT-L/14
    embedding_dim: int = 768
    
    # Whether to use OpenCLIP (False = use HuggingFace transformers)
    use_openclip: bool = False
    
    # OpenCLIP settings (if use_openclip=True)
    openclip_model: str = "ViT-L-14"
    openclip_pretrained: str = "openai"


@dataclass
class FashionAttributes:
    """Fashion-specific attributes matching the fine-tuned model training."""
    
    # COLORS - Matching training data
    colors: List[str] = field(default_factory=lambda: [
        # Neutral / Earth Tones
        "charcoal grey", "beige", "cream", "olive green", "camel", "navy blue",
        # Vibrant / Bold
        "electric blue", "crimson red", "canary yellow", "emerald green", "royal purple",
        # Pastel / Soft
        "dusty pink", "mint green", "lavender", "baby blue", "peach",
        # Monochrome / Dark
        "matte black", "slate grey", "midnight blue", "dark burgundy",
    ])
    
    # CLOTHING TYPES - Matching training data
    clothing_formal: List[str] = field(default_factory=lambda: [
        "tailored blazer and dress trousers",
        "crisp button-down oxford shirt",
        "silk blouse with pencil skirt",
        "charcoal three-piece suit",
        "structured waistcoat and slacks",
    ])
    
    clothing_casual: List[str] = field(default_factory=lambda: [
        "oversized cotton hoodie",
        "graphic crewneck t-shirt",
        "relaxed denim jacket",
        "knitted turtleneck sweater",
        "flannel plaid shirt",
        "raincoat",
    ])
    
    clothing_outerwear: List[str] = field(default_factory=lambda: [
        "beige trench coat",
        "leather biker jacket",
        "puffer jacket",
        "wool peacoat",
        "utility field jacket",
    ])
    
    # Legacy categories (for backwards compatibility)
    categories: List[str] = field(default_factory=lambda: [
        "shirt", "t-shirt", "blouse", "sweater", "jacket", "coat",
        "dress", "skirt", "pants", "jeans", "shorts", "suit",
        "hoodie", "cardigan", "blazer", "vest", "top", "jumpsuit"
    ])
    
    # ENVIRONMENTS - Matching training data
    env_office: List[str] = field(default_factory=lambda: [
        "modern open-plan office background",
        "glass-walled conference room",
        "minimalist office cubicle",
        "creative coworking space with plants",
        "executive office with bookshelf",
    ])
    
    env_urban: List[str] = field(default_factory=lambda: [
        "busy downtown city street during golden hour",
        "quiet brick alleyway with soft shadows",
        "modern concrete city plaza",
        "subway station entrance",
        "city rooftop with skyline view",
    ])
    
    env_nature: List[str] = field(default_factory=lambda: [
        "sunny public park with green grass",
        "shaded park bench under oak trees",
        "botanical garden path",
        "city park with a fountain background",
        "autumn forest trail",
    ])
    
    env_home: List[str] = field(default_factory=lambda: [
        "cozy living room with natural window light",
        "modern kitchen island",
        "home study desk area",
        "minimalist bedroom corner",
        "bright apartment balcony",
    ])
    
    # Legacy scenes (for backwards compatibility)
    scenes: List[str] = field(default_factory=lambda: [
        "office", "street", "park", "beach", "home", "gym",
        "outdoor", "indoor", "urban", "nature"
    ])
    
    # Style descriptors
    styles: List[str] = field(default_factory=lambda: [
        "professional", "casual", "elegant", "relaxed", "sophisticated",
        "modern", "classic", "minimalist", "chic", "smart casual"
    ])
    
    # Pattern attributes
    patterns: List[str] = field(default_factory=lambda: [
        "solid", "striped", "plaid", "checkered", "floral", "polka dot",
        "geometric", "abstract", "animal print"
    ])
    
    def get_all_clothing(self) -> List[str]:
        """Get all clothing types."""
        return self.clothing_formal + self.clothing_casual + self.clothing_outerwear
    
    def get_all_environments(self) -> List[str]:
        """Get all environment descriptions."""
        return self.env_office + self.env_urban + self.env_nature + self.env_home


@dataclass
class InferenceConfig:
    """Inference configuration settings."""
    
    # Vector database
    vectordb_path: str = "./vectordb_finetuned"
    collection_name: str = "finetuned_fashion_clip"
    
    # Search parameters
    default_top_k: int = 10
    
    # Use color extraction in hybrid search
    use_color_matching: bool = True
    color_weight: float = 0.2
    
    # Use scene/environment matching
    use_scene_matching: bool = True
    scene_weight: float = 0.1
    
    # Re-ranking
    enable_reranking: bool = True


@dataclass
class TrainingConfig:
    """Training configuration (for reference)."""
    
    # These match what was used in Kaggle training
    batch_size: int = 8
    num_epochs: int = 35
    learning_rate: float = 1e-6
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    gradient_accumulation_steps: int = 4
    use_fp16: bool = True
    gradient_checkpointing: bool = True
    temperature: float = 0.07
    use_hard_negatives: bool = True
    hard_negative_ratio: float = 0.4


@dataclass
class DataConfig:
    """Data configuration settings."""
    
    # Local fashion data directory
    image_dir: str = "../fashion-data"
    
    # Image preprocessing (matching ViT-L/14)
    image_size: int = 224
    
    # Maximum samples (for testing/debugging)
    max_samples: Optional[int] = None
    
    # Number of data loading workers
    num_workers: int = 4


def get_default_config():
    """Get default configuration optimized for the fine-tuned model."""
    return {
        "model": ModelConfig(),
        "attributes": FashionAttributes(),
        "inference": InferenceConfig(),
        "training": TrainingConfig(),
        "data": DataConfig()
    }
