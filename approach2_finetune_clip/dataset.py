"""
Fashion Dataset and Caption Generator for CLIP Fine-tuning.

This module provides:
1. FashionCaptionGenerator - Generates fashion-focused captions for images
2. FashionDataset - PyTorch dataset for CLIP fine-tuning
3. Data loading utilities for various fashion datasets
"""

import os
import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
from tqdm import tqdm

try:
    from transformers import CLIPProcessor, CLIPTokenizer
except ImportError:
    print("Warning: transformers not installed. Some features may not work.")

try:
    import open_clip
except ImportError:
    print("Warning: open_clip not installed. Using HuggingFace CLIP.")

from .config import DataConfig, FashionAttributes


class FashionCaptionGenerator:
    """
    Generate fashion-specific captions for images.
    
    Supports multiple caption styles:
    - attribute: "[color] [category] in [style] style"
    - descriptive: "A person wearing a [detailed description]"
    - minimal: "[category]"
    """
    
    def __init__(self, config: Optional[FashionAttributes] = None):
        self.config = config or FashionAttributes()
        
        # Caption templates for different styles
        self.templates = {
            "attribute": [
                "{color} {category}",
                "a {color} {category}",
                "{color} {category} in {style} style",
                "person wearing {color} {category}",
                "{color} {pattern} {category}",
            ],
            "descriptive": [
                "a person wearing a {color} {category}",
                "someone dressed in a {style} {color} {category}",
                "a {color} {category} with {pattern} pattern",
                "a stylish {color} {category} for {scene}",
                "fashion photo of a {color} {category}",
            ],
            "minimal": [
                "{category}",
                "{color} {category}",
            ],
            "hard_negative": [
                # Templates for creating hard negatives
                "{alt_color} {category}",
                "{color} {alt_category}",
            ]
        }
    
    def generate_caption(
        self,
        category: Optional[str] = None,
        color: Optional[str] = None,
        style: Optional[str] = None,
        pattern: Optional[str] = None,
        scene: Optional[str] = None,
        template_style: str = "attribute"
    ) -> str:
        """Generate a fashion caption from attributes."""
        # Get random values if not provided
        category = category or random.choice(self.config.categories)
        color = color or random.choice(self.config.colors)
        style = style or random.choice(self.config.styles)
        pattern = pattern or random.choice(self.config.patterns)
        scene = scene or random.choice(self.config.scenes)
        
        # Select template
        templates = self.templates.get(template_style, self.templates["attribute"])
        template = random.choice(templates)
        
        # Fill in template
        caption = template.format(
            category=category,
            color=color,
            style=style,
            pattern=pattern,
            scene=scene
        )
        
        return caption
    
    def generate_hard_negative(
        self,
        original_caption: str,
        original_attrs: Dict[str, str]
    ) -> str:
        """
        Generate a hard negative caption by swapping one attribute.
        
        This is crucial for teaching CLIP to distinguish:
        - "red shirt blue pants" vs "blue shirt red pants"
        """
        # Choose an attribute to swap
        swap_attr = random.choice(["color", "category"])
        
        attrs = original_attrs.copy()
        
        if swap_attr == "color":
            # Swap to a different color
            alt_colors = [c for c in self.config.colors if c != attrs.get("color")]
            attrs["alt_color"] = random.choice(alt_colors) if alt_colors else "different"
            attrs["alt_category"] = attrs.get("category", "clothing")
        else:
            # Swap to a different category
            alt_cats = [c for c in self.config.categories if c != attrs.get("category")]
            attrs["alt_category"] = random.choice(alt_cats) if alt_cats else "item"
            attrs["alt_color"] = attrs.get("color", "colored")
        
        template = random.choice(self.templates["hard_negative"])
        return template.format(**attrs)
    
    def generate_multiple_captions(
        self,
        attributes: Dict[str, str],
        num_captions: int = 5
    ) -> List[str]:
        """Generate multiple variants of captions for the same image."""
        captions = []
        template_styles = ["attribute", "descriptive", "minimal"]
        
        for _ in range(num_captions):
            style = random.choice(template_styles)
            caption = self.generate_caption(
                category=attributes.get("category"),
                color=attributes.get("color"),
                style=attributes.get("style"),
                pattern=attributes.get("pattern"),
                scene=attributes.get("scene"),
                template_style=style
            )
            captions.append(caption)
        
        return captions


class FashionDataset(Dataset):
    """
    PyTorch Dataset for CLIP fine-tuning on fashion data.
    
    Supports:
    - Local image directory with auto-generated captions
    - Pre-annotated datasets with captions
    - Hard negative sampling
    - Data augmentation
    """
    
    def __init__(
        self,
        image_dir: str,
        processor: Optional[object] = None,
        config: Optional[DataConfig] = None,
        annotations: Optional[Dict[str, Dict]] = None,
        caption_generator: Optional[FashionCaptionGenerator] = None,
        transform: Optional[object] = None,
        is_training: bool = True,
        use_openclip: bool = False
    ):
        self.image_dir = Path(image_dir)
        self.config = config or DataConfig()
        self.processor = processor
        self.annotations = annotations or {}
        self.caption_generator = caption_generator or FashionCaptionGenerator()
        self.transform = transform
        self.is_training = is_training
        self.use_openclip = use_openclip
        
        # Collect image paths
        self.image_paths = self._collect_images()
        
        # Limit samples if specified
        if self.config.max_samples:
            self.image_paths = self.image_paths[:self.config.max_samples]
        
        print(f"Loaded {len(self.image_paths)} images from {image_dir}")
    
    def _collect_images(self) -> List[Path]:
        """Collect all image files from directory."""
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        image_paths = []
        
        if self.image_dir.is_dir():
            for ext in valid_extensions:
                image_paths.extend(self.image_dir.glob(f"**/*{ext}"))
        
        return sorted(image_paths)
    
    def _get_annotations(self, image_path: Path) -> Dict[str, str]:
        """Get or generate annotations for an image."""
        filename = image_path.name
        
        if filename in self.annotations:
            return self.annotations[filename]
        
        # Auto-generate basic annotations from filename if possible
        # E.g., "red_dress_001.jpg" -> {"color": "red", "category": "dress"}
        attrs = self._parse_filename(filename)
        
        return attrs
    
    def _parse_filename(self, filename: str) -> Dict[str, str]:
        """Parse attributes from filename."""
        # Remove extension
        name = Path(filename).stem.lower()
        
        # Try to extract color and category
        attrs = {}
        
        for color in FashionAttributes().colors:
            if color in name:
                attrs["color"] = color
                break
        
        for category in FashionAttributes().categories:
            if category in name:
                attrs["category"] = category
                break
        
        return attrs
    
    def _load_image(self, image_path: Path) -> Image.Image:
        """Load and preprocess image."""
        try:
            image = Image.open(image_path).convert("RGB")
            
            if self.transform:
                image = self.transform(image)
            
            return image
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # Return a blank image as fallback
            return Image.new("RGB", (self.config.image_size, self.config.image_size))
    
    def __len__(self) -> int:
        return len(self.image_paths)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        image_path = self.image_paths[idx]
        
        # Load image
        image = self._load_image(image_path)
        
        # Get annotations and generate caption
        attrs = self._get_annotations(image_path)
        caption = self.caption_generator.generate_caption(**attrs)
        
        # Process image and text
        if self.use_openclip:
            # OpenCLIP processing
            if self.processor:
                image_tensor = self.processor(image)
            else:
                image_tensor = image
            
            return {
                "image": image_tensor,
                "text": caption,
                "image_path": str(image_path),
                "attributes": attrs
            }
        else:
            # HuggingFace CLIP processing
            if self.processor:
                inputs = self.processor(
                    images=image,
                    text=caption,
                    return_tensors="pt",
                    padding="max_length",
                    truncation=True,
                    max_length=77
                )
                
                return {
                    "pixel_values": inputs.pixel_values.squeeze(0),
                    "input_ids": inputs.input_ids.squeeze(0),
                    "attention_mask": inputs.attention_mask.squeeze(0),
                    "text": caption,
                    "image_path": str(image_path),
                    "attributes": attrs
                }
            else:
                return {
                    "image": image,
                    "text": caption,
                    "image_path": str(image_path),
                    "attributes": attrs
                }


class HardNegativeDataset(Dataset):
    """
    Dataset wrapper that includes hard negatives for contrastive learning.
    
    For each (image, positive_text) pair, also provides hard negative texts
    to improve compositional understanding.
    """
    
    def __init__(
        self,
        base_dataset: FashionDataset,
        hard_negative_ratio: float = 0.3
    ):
        self.base_dataset = base_dataset
        self.hard_negative_ratio = hard_negative_ratio
        self.caption_generator = base_dataset.caption_generator
    
    def __len__(self) -> int:
        return len(self.base_dataset)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.base_dataset[idx]
        
        # With some probability, add a hard negative
        if random.random() < self.hard_negative_ratio:
            hard_neg = self.caption_generator.generate_hard_negative(
                item["text"],
                item.get("attributes", {})
            )
            item["hard_negative_text"] = hard_neg
        
        return item


def create_dataloaders(
    image_dir: str,
    processor: object,
    config: DataConfig,
    batch_size: int = 32,
    val_split: float = 0.1,
    use_openclip: bool = False
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and validation dataloaders.
    
    Args:
        image_dir: Path to image directory
        processor: CLIP processor for preprocessing
        config: Data configuration
        batch_size: Batch size for training
        val_split: Validation split ratio
        use_openclip: Whether to use OpenCLIP format
    
    Returns:
        train_loader, val_loader
    """
    # Create full dataset
    full_dataset = FashionDataset(
        image_dir=image_dir,
        processor=processor,
        config=config,
        is_training=True,
        use_openclip=use_openclip
    )
    
    # Split into train/val
    total_size = len(full_dataset)
    val_size = int(total_size * val_split)
    train_size = total_size - val_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader


def load_fashion_annotations(annotations_path: str) -> Dict[str, Dict]:
    """
    Load fashion annotations from a JSON file.
    
    Expected format:
    {
        "image1.jpg": {
            "category": "dress",
            "color": "red",
            "style": "formal",
            ...
        },
        ...
    }
    """
    annotations_path = Path(annotations_path)
    
    if annotations_path.exists():
        with open(annotations_path, 'r') as f:
            return json.load(f)
    
    return {}


def generate_annotations_from_images(
    image_dir: str,
    output_path: str,
    use_color_extraction: bool = True,
    use_clip_classification: bool = True
) -> Dict[str, Dict]:
    """
    Generate annotations for images using color extraction and CLIP classification.
    
    This creates a pseudo-labeled dataset for fine-tuning.
    """
    from .color_utils import extract_dominant_colors
    
    image_dir = Path(image_dir)
    annotations = {}
    
    valid_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
    image_paths = []
    
    for ext in valid_extensions:
        image_paths.extend(image_dir.glob(f"**/*{ext}"))
    
    print(f"Generating annotations for {len(image_paths)} images...")
    
    for image_path in tqdm(image_paths):
        try:
            image = Image.open(image_path).convert("RGB")
            
            attrs = {}
            
            if use_color_extraction:
                colors = extract_dominant_colors(image)
                if colors:
                    attrs["color"] = colors[0]["name"]
            
            # Add minimal annotation
            annotations[image_path.name] = attrs
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
            continue
    
    # Save annotations
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w') as f:
        json.dump(annotations, f, indent=2)
    
    print(f"Saved annotations to {output_path}")
    return annotations
