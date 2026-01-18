"""
Index builder for creating and managing the vector database.
Uses ChromaDB for efficient similarity search.
"""

import os
import chromadb
from chromadb.config import Settings
from PIL import Image
from tqdm import tqdm
from typing import List, Optional
import json
import numpy as np

from .feature_extractor import FeatureExtractor
from .color_utils import ColorExtractor, get_color_description


class IndexBuilder:
    """Build and manage the fashion image index."""
    
    def __init__(
        self,
        persist_directory: str = "./vectordb",
        collection_name: str = "fashion_images"
    ):
        """
        Initialize the index builder.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the collection in ChromaDB
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Initialize extractors
        print("Initializing feature extractors...")
        self.feature_extractor = FeatureExtractor()
        self.color_extractor = ColorExtractor()
        
        # Initialize ChromaDB
        print("Initializing ChromaDB...")
        self.client = chromadb.PersistentClient(path=persist_directory)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Fashion image embeddings with metadata"}
        )
        
        print(f"Index initialized. Current size: {self.collection.count()}")
    
    def process_image(self, image_path: str) -> dict:
        """
        Process a single image and extract all features.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with all extracted features
        """
        image = Image.open(image_path).convert('RGB')
        
        # Extract CLIP features and classifications
        clip_features = self.feature_extractor.extract_all_features(image)
        
        # Extract color features
        color_features = self.color_extractor.extract_colors(image)
        
        return {
            'embedding': clip_features['embedding'],
            'top_scene': clip_features['top_scene'],
            'top_style': clip_features['top_style'],
            'scenes': clip_features['scenes'],
            'styles': clip_features['styles'],
            'colors': color_features['color_names'],
            'color_histogram': color_features['histogram'],
            'color_description': get_color_description(color_features)
        }
    
    def index_images(
        self,
        image_directory: str,
        batch_size: int = 50,
        skip_existing: bool = True
    ):
        """
        Index all images in a directory.
        
        Args:
            image_directory: Path to directory containing images
            batch_size: Number of images to process before committing
            skip_existing: Skip images already in the index
        """
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
        image_files = []
        
        for filename in os.listdir(image_directory):
            ext = os.path.splitext(filename)[1].lower()
            if ext in image_extensions:
                image_files.append(filename)
        
        print(f"Found {len(image_files)} images to index")
        
        # Get existing IDs if skipping
        existing_ids = set()
        if skip_existing:
            try:
                result = self.collection.get()
                existing_ids = set(result['ids']) if result['ids'] else set()
                print(f"Skipping {len(existing_ids)} already indexed images")
            except Exception:
                pass
        
        # Process images in batches
        batch_embeddings = []
        batch_ids = []
        batch_metadatas = []
        
        processed = 0
        skipped = 0
        errors = 0
        
        for filename in tqdm(image_files, desc="Indexing images"):
            image_id = os.path.splitext(filename)[0]
            
            # Skip if already indexed
            if image_id in existing_ids:
                skipped += 1
                continue
            
            image_path = os.path.join(image_directory, filename)
            
            try:
                # Process image
                features = self.process_image(image_path)
                
                # Prepare metadata
                metadata = {
                    'filename': filename,
                    'path': image_path,
                    'scene': features['top_scene'],
                    'style': features['top_style'],
                    'colors': ', '.join(features['colors'][:3]),
                    'color_description': features['color_description'],
                    'color_histogram': json.dumps(features['color_histogram'])
                }
                
                batch_embeddings.append(features['embedding'].tolist())
                batch_ids.append(image_id)
                batch_metadatas.append(metadata)
                processed += 1
                
                # Commit batch
                if len(batch_ids) >= batch_size:
                    self._add_batch(batch_ids, batch_embeddings, batch_metadatas)
                    batch_embeddings = []
                    batch_ids = []
                    batch_metadatas = []
                    
            except Exception as e:
                errors += 1
                if errors <= 5:
                    print(f"\nError processing {filename}: {e}")
                elif errors == 6:
                    print("\n... suppressing further error messages")
        
        # Add remaining batch
        if batch_ids:
            self._add_batch(batch_ids, batch_embeddings, batch_metadatas)
        
        print(f"\nIndexing complete!")
        print(f"  Processed: {processed}")
        print(f"  Skipped: {skipped}")
        print(f"  Errors: {errors}")
        print(f"  Total in index: {self.collection.count()}")
    
    def _add_batch(self, ids: List[str], embeddings: List[List[float]], metadatas: List[dict]):
        """Add a batch of items to the collection."""
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas
        )
    
    def get_collection_stats(self) -> dict:
        """Get statistics about the indexed collection."""
        count = self.collection.count()
        
        if count == 0:
            return {'count': 0, 'scenes': {}, 'styles': {}, 'colors': {}}
        
        # Sample some items to get distribution
        sample_size = min(500, count)
        results = self.collection.get(
            limit=sample_size,
            include=['metadatas']
        )
        
        scenes = {}
        styles = {}
        colors = {}
        
        for metadata in results['metadatas']:
            scene = metadata.get('scene', 'unknown')
            style = metadata.get('style', 'unknown')
            color_list = metadata.get('colors', '').split(', ')
            
            scenes[scene] = scenes.get(scene, 0) + 1
            styles[style] = styles.get(style, 0) + 1
            for color in color_list:
                if color:
                    colors[color] = colors.get(color, 0) + 1
        
        return {
            'count': count,
            'scenes': dict(sorted(scenes.items(), key=lambda x: -x[1])),
            'styles': dict(sorted(styles.items(), key=lambda x: -x[1])),
            'colors': dict(sorted(colors.items(), key=lambda x: -x[1])[:10])
        }
    
    def clear_index(self):
        """Clear all data from the index."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"description": "Fashion image embeddings with metadata"}
        )
        print("Index cleared.")
