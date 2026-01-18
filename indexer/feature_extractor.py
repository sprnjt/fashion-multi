"""
Feature extraction module using CLIP for visual embeddings
and scene classification using CLIP zero-shot prompts.
"""

import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import List, Tuple, Optional
import numpy as np


# Scene categories for fashion context
SCENE_CATEGORIES = [
    "office interior",
    "urban street",
    "park outdoors",
    "home interior",
    "beach",
    "formal event",
    "casual setting",
    "gym or sports",
    "restaurant or cafe",
    "shopping mall",
    "studio photoshoot",
    "nature outdoors"
]

# Style/vibe categories
STYLE_CATEGORIES = [
    "formal professional",
    "casual relaxed",
    "sporty athletic",
    "elegant dressy",
    "streetwear urban",
    "bohemian artistic",
    "minimalist simple",
    "colorful vibrant"
]


class FeatureExtractor:
    """Extract visual features using CLIP model."""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str = None):
        """
        Initialize the feature extractor.
        
        Args:
            model_name: HuggingFace model identifier for CLIP
            device: 'cuda' or 'cpu', auto-detected if None
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Loading CLIP model on {self.device}...")
        
        # Use safetensors format to avoid PyTorch vulnerability (CVE-2025-32434)
        self.model = CLIPModel.from_pretrained(model_name, use_safetensors=True).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        
        # Pre-compute text embeddings for scene and style categories
        self._precompute_category_embeddings()
        print("Feature extractor initialized.")
    
    def _precompute_category_embeddings(self):
        """Pre-compute embeddings for scene and style categories."""
        scene_prompts = [f"a photo of a person in {scene}" for scene in SCENE_CATEGORIES]
        style_prompts = [f"a person wearing {style} outfit" for style in STYLE_CATEGORIES]
        
        with torch.no_grad():
            # Scene embeddings
            scene_inputs = self.processor(text=scene_prompts, return_tensors="pt", padding=True)
            scene_inputs = {k: v.to(self.device) for k, v in scene_inputs.items()}
            self.scene_embeddings = self.model.get_text_features(**scene_inputs)
            self.scene_embeddings = self.scene_embeddings / self.scene_embeddings.norm(dim=-1, keepdim=True)
            
            # Style embeddings
            style_inputs = self.processor(text=style_prompts, return_tensors="pt", padding=True)
            style_inputs = {k: v.to(self.device) for k, v in style_inputs.items()}
            self.style_embeddings = self.model.get_text_features(**style_inputs)
            self.style_embeddings = self.style_embeddings / self.style_embeddings.norm(dim=-1, keepdim=True)
    
    def extract_image_embedding(self, image: Image.Image) -> np.ndarray:
        """
        Extract CLIP embedding for an image.
        
        Args:
            image: PIL Image object
            
        Returns:
            Normalized embedding vector as numpy array
        """
        with torch.no_grad():
            inputs = self.processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            embeddings = self.model.get_image_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy().flatten()
    
    def extract_text_embedding(self, text: str) -> np.ndarray:
        """
        Extract CLIP embedding for text query.
        
        Args:
            text: Text string to embed
            
        Returns:
            Normalized embedding vector as numpy array
        """
        with torch.no_grad():
            inputs = self.processor(text=[text], return_tensors="pt", padding=True)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            embeddings = self.model.get_text_features(**inputs)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            return embeddings.cpu().numpy().flatten()
    
    def classify_scene(self, image: Image.Image, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Classify the scene/environment in an image.
        
        Args:
            image: PIL Image object
            top_k: Number of top predictions to return
            
        Returns:
            List of (scene_name, confidence) tuples
        """
        image_embedding = self.extract_image_embedding(image)
        image_embedding = torch.tensor(image_embedding).to(self.device)
        
        # Compute similarities
        similarities = (image_embedding @ self.scene_embeddings.T).cpu().numpy()
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [(SCENE_CATEGORIES[i], float(similarities[i])) for i in top_indices]
        
        return results
    
    def classify_style(self, image: Image.Image, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Classify the style/vibe of the outfit in an image.
        
        Args:
            image: PIL Image object
            top_k: Number of top predictions to return
            
        Returns:
            List of (style_name, confidence) tuples
        """
        image_embedding = self.extract_image_embedding(image)
        image_embedding = torch.tensor(image_embedding).to(self.device)
        
        # Compute similarities
        similarities = (image_embedding @ self.style_embeddings.T).cpu().numpy()
        
        # Get top-k
        top_indices = np.argsort(similarities)[::-1][:top_k]
        results = [(STYLE_CATEGORIES[i], float(similarities[i])) for i in top_indices]
        
        return results
    
    def extract_all_features(self, image: Image.Image) -> dict:
        """
        Extract all features from an image.
        
        Args:
            image: PIL Image object
            
        Returns:
            Dictionary with 'embedding', 'scenes', 'styles'
        """
        embedding = self.extract_image_embedding(image)
        scenes = self.classify_scene(image)
        styles = self.classify_style(image)
        
        return {
            'embedding': embedding,
            'scenes': scenes,
            'styles': styles,
            'top_scene': scenes[0][0] if scenes else 'unknown',
            'top_style': styles[0][0] if styles else 'unknown'
        }


class BatchFeatureExtractor(FeatureExtractor):
    """Batch processing variant of FeatureExtractor for efficiency."""
    
    def extract_batch_embeddings(self, images: List[Image.Image], batch_size: int = 32) -> np.ndarray:
        """
        Extract embeddings for a batch of images.
        
        Args:
            images: List of PIL Image objects
            batch_size: Processing batch size
            
        Returns:
            Array of embeddings (N x embedding_dim)
        """
        all_embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(images), batch_size):
                batch = images[i:i+batch_size]
                inputs = self.processor(images=batch, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                embeddings = self.model.get_image_features(**inputs)
                embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
                all_embeddings.append(embeddings.cpu().numpy())
        
        return np.vstack(all_embeddings)
