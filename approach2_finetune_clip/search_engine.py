"""
Search Engine for Fine-tuned Fashion CLIP (ViT-L/14).

This module implements:
1. Image indexing with fine-tuned CLIP embeddings
2. Hybrid search combining CLIP + color matching
3. Query processing and re-ranking
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
from tqdm import tqdm

try:
    import chromadb
except ImportError:
    print("Warning: chromadb not installed. Run: pip install chromadb")

try:
    from transformers import CLIPModel, CLIPProcessor
except ImportError:
    print("Warning: transformers not installed. Run: pip install transformers")

# Support both package and standalone imports
try:
    from .config import ModelConfig, InferenceConfig, FashionAttributes
    from .color_utils import extract_dominant_colors, get_color_name
except ImportError:
    from config import ModelConfig, InferenceConfig, FashionAttributes
    from color_utils import extract_dominant_colors, get_color_name



class FineTunedFashionSearchEngine:
    """
    Search engine using fine-tuned Fashion CLIP (ViT-L/14).
    
    Trained on:
    - 20 colors (neutral, vibrant, pastel, monochrome)
    - 16 clothing types (formal, casual, outerwear)
    - 20 environments (office, urban, nature, home)
    
    Features:
    - Fine-tuned CLIP ViT-L/14 (768-dim embeddings)
    - Hybrid search with color matching
    - Query parsing for compositional queries
    - Re-ranking with multiple signals
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        model_config: Optional[ModelConfig] = None,
        inference_config: Optional[InferenceConfig] = None,
        device: str = None
    ):
        # Auto-detect device
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        
        self.device = device
        self.model_config = model_config or ModelConfig()
        self.inference_config = inference_config or InferenceConfig()
        
        # Use provided model_path or default from config
        this_dir = Path(__file__).parent
        
        if model_path:
            self.model_path = model_path
        else:
            # Default to best_model in the same directory as this file
            default_path = this_dir / "best_model"
            self.model_path = str(default_path) if default_path.exists() else None
        
        # Fix vectordb path to be absolute (relative to this module)
        if inference_config is None:
            self.inference_config = InferenceConfig()
            # Make vectordb path absolute
            vectordb_path = this_dir / "vectordb_finetuned"
            self.inference_config.vectordb_path = str(vectordb_path)
        else:
            self.inference_config = inference_config
            # If relative path, make it absolute
            if not Path(self.inference_config.vectordb_path).is_absolute():
                vectordb_path = this_dir / self.inference_config.vectordb_path
                self.inference_config.vectordb_path = str(vectordb_path)
        
        # Model components
        self.model = None
        self.processor = None
        
        # Vector database
        self.db_client = None
        self.collection = None
        
        # Fashion attributes for query parsing
        self.attributes = FashionAttributes()
        
        # Load model
        self._load_model()
        
        # Initialize database
        self._init_database()

    
    def _load_model(self):
        """Load the fine-tuned CLIP model."""
        print(f"Loading model on {self.device}...")
        
        if self.model_path and Path(self.model_path).exists():
            # Load fine-tuned model
            print(f"Loading fine-tuned model from: {self.model_path}")
            self.model = CLIPModel.from_pretrained(self.model_path)
            self.processor = CLIPProcessor.from_pretrained(self.model_path)
            print("[OK] Fine-tuned ViT-L/14 model loaded!")
        else:
            # Fall back to base model
            print(f"Fine-tuned model not found, loading base: {self.model_config.clip_model_name}")
            self.model = CLIPModel.from_pretrained(self.model_config.clip_model_name)
            self.processor = CLIPProcessor.from_pretrained(self.model_config.clip_model_name)
            print("[OK] Base CLIP model loaded (not fine-tuned)")
        
        self.model = self.model.to(self.device)
        self.model.eval()
        
        # Print model info
        params = sum(p.numel() for p in self.model.parameters())
        print(f"  Parameters: {params:,}")
        print(f"  Embedding dim: {self.model_config.embedding_dim}")
    
    def _init_database(self):
        """Initialize ChromaDB for vector storage."""
        db_path = Path(self.inference_config.vectordb_path)
        db_path.mkdir(parents=True, exist_ok=True)
        
        self.db_client = chromadb.PersistentClient(path=str(db_path))
        
        # Get or create collection
        try:
            self.collection = self.db_client.get_collection(
                name=self.inference_config.collection_name
            )
            print(f"Loaded collection: {self.collection.count()} images")
        except:
            self.collection = self.db_client.create_collection(
                name=self.inference_config.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print("Created new collection")
    
    @torch.no_grad()
    def encode_image(self, image: Union[Image.Image, str, Path]) -> np.ndarray:
        """
        Encode an image to embedding.
        
        Args:
            image: PIL Image or path to image
        
        Returns:
            Normalized 768-dim embedding array
        """
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        embedding = self.model.get_image_features(**inputs)
        
        # Normalize
        embedding = F.normalize(embedding, dim=-1)
        
        return embedding.cpu().numpy().squeeze()
    
    @torch.no_grad()
    def encode_text(self, text: str) -> np.ndarray:
        """
        Encode text query to embedding.
        
        Args:
            text: Text query
        
        Returns:
            Normalized 768-dim embedding array
        """
        inputs = self.processor(
            text=[text], 
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77
        ).to(self.device)
        embedding = self.model.get_text_features(**inputs)
        
        # Normalize
        embedding = F.normalize(embedding, dim=-1)
        
        return embedding.cpu().numpy().squeeze()
    
    def index_images(
        self,
        image_dir: str,
        batch_size: int = 16,
        force_reindex: bool = False
    ):
        """
        Index all images in a directory.
        
        Args:
            image_dir: Path to image directory
            batch_size: Batch size for encoding
            force_reindex: Whether to clear and rebuild index
        """
        image_dir = Path(image_dir)
        
        if force_reindex:
            # Clear existing collection
            try:
                self.db_client.delete_collection(self.inference_config.collection_name)
            except:
                pass
            self.collection = self.db_client.create_collection(
                name=self.inference_config.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print("Cleared existing index")
        
        # Collect image paths
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
        image_paths = []
        
        for ext in valid_extensions:
            image_paths.extend(image_dir.glob(f"**/*{ext}"))
        
        image_paths = sorted(image_paths)
        print(f"Found {len(image_paths)} images")
        
        # Get already indexed images
        existing_ids = set()
        if self.collection.count() > 0:
            existing = self.collection.get()
            existing_ids = set(existing["ids"])
        
        # Filter out already indexed
        new_paths = [p for p in image_paths if str(p) not in existing_ids]
        print(f"New images to index: {len(new_paths)}")
        
        if not new_paths:
            print("No new images to index")
            return
        
        # Process images
        for i in tqdm(range(0, len(new_paths), batch_size), desc="Indexing"):
            batch_paths = new_paths[i:i + batch_size]
            
            ids = []
            embeddings = []
            metadatas = []
            
            for path in batch_paths:
                try:
                    # Load image
                    image = Image.open(path).convert("RGB")
                    
                    # Get embedding
                    embedding = self.encode_image(image)
                    
                    # Extract colors
                    colors = []
                    try:
                        color_info = extract_dominant_colors(image, n_colors=3)
                        colors = [c["name"] for c in color_info] if color_info else []
                    except:
                        pass
                    
                    # Create metadata
                    metadata = {
                        "filename": path.name,
                        "path": str(path),
                        "colors": ",".join(colors) if colors else "unknown",
                        "primary_color": colors[0] if colors else "unknown"
                    }
                    
                    ids.append(str(path))
                    embeddings.append(embedding.tolist())
                    metadatas.append(metadata)
                    
                except Exception as e:
                    print(f"Error: {path} - {e}")
                    continue
            
            # Add to collection
            if ids:
                self.collection.add(
                    ids=ids,
                    embeddings=embeddings,
                    metadatas=metadatas
                )
        
        print(f"Indexed {len(new_paths)} images. Total: {self.collection.count()}")
    
    def parse_query(self, query: str) -> Dict:
        """
        Parse natural language query to extract attributes.
        
        Args:
            query: Natural language query
        
        Returns:
            Dictionary with extracted attributes and prompts
        """
        query_lower = query.lower()
        
        # Extract colors (including multi-word colors)
        found_colors = []
        for color in self.attributes.colors:
            if color.lower() in query_lower:
                found_colors.append(color)
        
        # Extract clothing types
        found_clothing = []
        for clothing in self.attributes.get_all_clothing():
            # Check for partial matches
            for word in clothing.lower().split():
                if len(word) > 3 and word in query_lower:
                    found_clothing.append(clothing)
                    break
        
        # Also check legacy categories
        found_categories = []
        for category in self.attributes.categories:
            if category in query_lower:
                found_categories.append(category)
        
        # Extract environments
        found_environments = []
        for env in self.attributes.get_all_environments():
            for word in env.lower().split():
                if len(word) > 3 and word in query_lower:
                    found_environments.append(env)
                    break
        
        # Also check legacy scenes
        found_scenes = []
        for scene in self.attributes.scenes:
            if scene in query_lower:
                found_scenes.append(scene)
        
        # Extract styles
        found_styles = []
        for style in self.attributes.styles:
            if style in query_lower:
                found_styles.append(style)
        
        # Generate search prompts
        prompts = [query]  # Original query
        
        # Add variations matching training templates
        if found_colors and (found_clothing or found_categories):
            for color in found_colors[:1]:
                for item in (found_clothing + found_categories)[:1]:
                    prompts.append(f"person wearing {color} {item}")
                    prompts.append(f"{color} {item}")
        
        if found_environments:
            prompts.append(f"{query} in {found_environments[0]}")
        
        return {
            "original_query": query,
            "colors": found_colors,
            "clothing": found_clothing,
            "categories": found_categories,
            "environments": found_environments,
            "scenes": found_scenes,
            "styles": found_styles,
            "prompts": prompts
        }
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        use_reranking: bool = True
    ) -> List[Dict]:
        """
        Search for images matching the query.
        
        Args:
            query: Natural language query
            top_k: Number of results to return
            use_reranking: Whether to apply re-ranking
        
        Returns:
            List of result dictionaries with path, score, and metadata
        """
        # Parse query
        parsed = self.parse_query(query)
        
        # Multi-prompt search
        all_results = {}
        
        for prompt in parsed["prompts"]:
            # Encode query
            query_embedding = self.encode_text(prompt)
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=min(top_k * 3, 100),
                include=["metadatas", "distances"]
            )
            
            # Aggregate results
            for i, id_ in enumerate(results["ids"][0]):
                distance = results["distances"][0][i]
                similarity = 1 - distance  # ChromaDB returns distance
                
                if id_ not in all_results:
                    all_results[id_] = {
                        "id": id_,
                        "path": results["metadatas"][0][i].get("path", id_),
                        "filename": results["metadatas"][0][i].get("filename", ""),
                        "metadata": results["metadatas"][0][i],
                        "similarity": similarity,
                        "prompt_scores": {}
                    }
                
                all_results[id_]["prompt_scores"][prompt] = similarity
        
        # Compute final scores
        results_list = list(all_results.values())
        
        for result in results_list:
            # Aggregate prompt scores (max across prompts)
            prompt_scores = list(result["prompt_scores"].values())
            result["clip_score"] = max(prompt_scores) if prompt_scores else 0
            
            # Color matching bonus
            color_bonus = 0
            if self.inference_config.use_color_matching and parsed["colors"]:
                image_colors = result["metadata"].get("colors", "").lower()
                for color in parsed["colors"]:
                    if color.lower() in image_colors:
                        color_bonus += 0.15
            
            result["color_score"] = min(color_bonus, 0.3)
            
            # Compute final score
            clip_weight = 1 - self.inference_config.color_weight
            result["score"] = (
                result["clip_score"] * clip_weight +
                result["color_score"] * self.inference_config.color_weight
            )
        
        # Sort by score
        results_list.sort(key=lambda x: x["score"], reverse=True)
        
        # Return top-k
        return results_list[:top_k]
    
    def get_similar_images(
        self,
        image: Union[Image.Image, str, Path],
        top_k: int = 10
    ) -> List[Dict]:
        """
        Find images similar to a reference image.
        
        Args:
            image: Reference image (PIL Image or path)
            top_k: Number of results
        
        Returns:
            List of similar image results
        """
        # Encode reference image
        query_embedding = self.encode_image(image)
        
        # Search
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k + 1,
            include=["metadatas", "distances"]
        )
        
        # Format results
        results_list = []
        ref_path = str(image) if isinstance(image, (str, Path)) else None
        
        for i, id_ in enumerate(results["ids"][0]):
            if ref_path and id_ == ref_path:
                continue  # Skip self
            
            results_list.append({
                "id": id_,
                "path": results["metadatas"][0][i].get("path", id_),
                "filename": results["metadatas"][0][i].get("filename", ""),
                "metadata": results["metadatas"][0][i],
                "similarity": 1 - results["distances"][0][i]
            })
        
        return results_list[:top_k]
    
    def get_index_stats(self) -> Dict:
        """Get statistics about the indexed collection."""
        count = self.collection.count()
        
        return {
            "total_images": count,
            "collection_name": self.inference_config.collection_name,
            "vectordb_path": self.inference_config.vectordb_path,
            "model_path": self.model_path or "base model",
            "embedding_dim": self.model_config.embedding_dim
        }


def create_search_engine(
    model_path: Optional[str] = None,
    vectordb_path: str = "./vectordb_finetuned"
) -> FineTunedFashionSearchEngine:
    """
    Factory function to create a search engine.
    
    Args:
        model_path: Path to fine-tuned model (default: ./best_model)
        vectordb_path: Path for vector database storage
    
    Returns:
        Configured FineTunedFashionSearchEngine
    """
    model_config = ModelConfig()
    inference_config = InferenceConfig(vectordb_path=vectordb_path)
    
    return FineTunedFashionSearchEngine(
        model_path=model_path,
        model_config=model_config,
        inference_config=inference_config
    )
