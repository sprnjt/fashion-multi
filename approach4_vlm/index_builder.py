"""
Index builder for VLM-based fashion retrieval.
Generates captions using InternVL3-1B and stores with embeddings in ChromaDB.
"""

import os
import json
import chromadb
from chromadb.config import Settings
from PIL import Image
from tqdm import tqdm
from typing import List, Optional, Dict
from sentence_transformers import SentenceTransformer
import numpy as np

from .caption_generator import CaptionGenerator


class VLMIndexBuilder:
    """Build and manage caption-based fashion image index."""
    
    def __init__(
        self,
        persist_directory: str = "./vectordb-vlm",
        collection_name: str = "fashion_captions"
    ):
        """
        Initialize the VLM index builder.
        
        Args:
            persist_directory: Directory to persist ChromaDB data
            collection_name: Name of the collection in ChromaDB
        """
        self.persist_directory = persist_directory
        self.collection_name = collection_name
        
        # Initialize caption generator
        print("Initializing caption generator...")
        self.caption_generator = CaptionGenerator()
        
        # Initialize text embedding model for caption similarity
        print("Loading text embedding model...")
        self.text_embedder = SentenceTransformer('all-MiniLM-L12-v2')
        
        # Initialize ChromaDB
        print("Initializing ChromaDB...")
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        
        print(f"VLM Index builder initialized. Collection has {self.collection.count()} items.")
    
    def process_image(self, image_path: str) -> Dict:
        """
        Process a single image: generate caption and embedding.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with caption, embedding, and metadata
        """
        # Generate detailed caption
        caption = self.caption_generator.generate_caption(image_path)
        
        # Generate embedding for the caption
        caption_embedding = self.text_embedder.encode(caption)
        
        return {
            'caption': caption,
            'embedding': caption_embedding.tolist(),
            'filename': os.path.basename(image_path),
            'path': image_path
        }
    
    def index_images(
        self,
        image_directory: str,
        batch_size: int = 10,
        skip_existing: bool = True,
        max_images: int = None,
        checkpoint_file: str = None
    ):
        """
        Index all images in a directory.
        
        Args:
            image_directory: Path to directory containing images
            batch_size: Number of images to process before committing
            skip_existing: Skip images already in the index
            max_images: Maximum number of images to index (None = all)
            checkpoint_file: File to save progress (for resume)
        """
        # Get list of image files
        valid_extensions = {'.jpg', '.jpeg', '.png', '.webp'}
        image_files = [
            f for f in os.listdir(image_directory)
            if os.path.splitext(f.lower())[1] in valid_extensions
        ]
        
        if max_images:
            image_files = image_files[:max_images]
        
        print(f"Found {len(image_files)} images to process")
        
        # Get existing IDs if skipping
        existing_ids = set()
        if skip_existing:
            try:
                existing_data = self.collection.get()
                existing_ids = set(existing_data['ids'])
                print(f"Found {len(existing_ids)} already indexed images")
            except Exception:
                pass
        
        # Load checkpoint if exists
        processed_ids = set()
        if checkpoint_file and os.path.exists(checkpoint_file):
            with open(checkpoint_file, 'r') as f:
                processed_ids = set(json.load(f))
            print(f"Loaded {len(processed_ids)} processed IDs from checkpoint")
        
        # Filter images to process
        images_to_process = [
            f for f in image_files 
            if f not in existing_ids and f not in processed_ids
        ]
        
        print(f"Will process {len(images_to_process)} new images")
        
        # Process in batches
        batch_ids = []
        batch_embeddings = []
        batch_metadatas = []
        batch_documents = []
        
        for filename in tqdm(images_to_process, desc="Indexing images"):
            image_path = os.path.join(image_directory, filename)
            
            try:
                # Process image
                result = self.process_image(image_path)
                
                batch_ids.append(filename)
                batch_embeddings.append(result['embedding'])
                batch_metadatas.append({
                    'filename': filename,
                    'path': image_path,
                    'caption': result['caption'][:500]  # Truncate for metadata
                })
                batch_documents.append(result['caption'])  # Full caption as document
                
                # Commit batch
                if len(batch_ids) >= batch_size:
                    self._add_batch(batch_ids, batch_embeddings, batch_metadatas, batch_documents)
                    
                    # Update checkpoint
                    if checkpoint_file:
                        processed_ids.update(batch_ids)
                        with open(checkpoint_file, 'w') as f:
                            json.dump(list(processed_ids), f)
                    
                    batch_ids = []
                    batch_embeddings = []
                    batch_metadatas = []
                    batch_documents = []
                    
            except Exception as e:
                print(f"Error processing {filename}: {e}")
                continue
        
        # Commit remaining
        if batch_ids:
            self._add_batch(batch_ids, batch_embeddings, batch_metadatas, batch_documents)
            if checkpoint_file:
                processed_ids.update(batch_ids)
                with open(checkpoint_file, 'w') as f:
                    json.dump(list(processed_ids), f)
        
        print(f"\nIndexing complete! Collection now has {self.collection.count()} items.")
    
    def _add_batch(
        self, 
        ids: List[str], 
        embeddings: List[List[float]], 
        metadatas: List[dict],
        documents: List[str]
    ):
        """Add a batch of items to the collection."""
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas,
            documents=documents
        )
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the indexed collection."""
        count = self.collection.count()
        
        if count == 0:
            return {"count": 0, "message": "Collection is empty"}
        
        # Sample some captions
        sample = self.collection.peek(limit=3)
        
        return {
            "count": count,
            "sample_captions": sample.get('documents', [])[:3],
            "persist_directory": self.persist_directory
        }
    
    def clear_index(self):
        """Clear all data from the index."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("Index cleared.")
