"""
Caption-based search engine for VLM fashion retrieval.
Matches queries against stored captions using text embeddings.
"""

import chromadb
from chromadb.config import Settings
import numpy as np
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import os


class VLMSearchEngine:
    """Caption-based search engine for fashion images."""
    
    def __init__(
        self,
        persist_directory: str = "./vectordb-vlm",
        collection_name: str = "fashion_captions"
    ):
        """
        Initialize the VLM search engine.
        
        Args:
            persist_directory: Path to ChromaDB storage
            collection_name: Name of the collection
        """
        print("Initializing VLM Search Engine...")
        
        # Load text embedding model (same as used for indexing)
        print("Loading text embedding model...")
        self.text_embedder = SentenceTransformer('all-MiniLM-L12-v2')
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get collection
        self.collection = self.client.get_collection(name=collection_name)
        
        print(f"Search engine ready. Collection has {self.collection.count()} images.")
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        include_captions: bool = True
    ) -> List[Dict]:
        """
        Search for images matching a natural language query.
        
        Args:
            query: Natural language search query
            top_k: Number of results to return
            include_captions: Whether to include captions in results
            
        Returns:
            List of dictionaries with search results
        """
        # Embed the query
        query_embedding = self.text_embedder.encode(query).tolist()
        
        # Search in ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )
        
        # Format results
        formatted_results = []
        
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                result = {
                    'rank': i + 1,
                    'id': doc_id,
                    'filename': results['metadatas'][0][i].get('filename', doc_id),
                    'path': results['metadatas'][0][i].get('path', ''),
                    'similarity': 1 - results['distances'][0][i],  # Convert distance to similarity
                }
                
                if include_captions:
                    result['caption'] = results['documents'][0][i] if results['documents'] else ''
                
                formatted_results.append(result)
        
        return formatted_results
    
    def search_by_keywords(
        self,
        keywords: List[str],
        top_k: int = 10,
        combine_method: str = "and"
    ) -> List[Dict]:
        """
        Search by specific keywords in captions.
        
        Args:
            keywords: List of keywords to search for
            top_k: Number of results to return
            combine_method: 'and' (all keywords) or 'or' (any keyword)
            
        Returns:
            List of matching results
        """
        # Create combined query from keywords
        if combine_method == "and":
            query = " ".join(keywords)
        else:
            # For 'or', search each keyword and combine results
            all_results = {}
            for keyword in keywords:
                results = self.search(keyword, top_k=top_k * 2)
                for r in results:
                    if r['id'] not in all_results:
                        all_results[r['id']] = r
                    else:
                        # Boost score for multiple keyword matches
                        all_results[r['id']]['similarity'] += r['similarity']
            
            sorted_results = sorted(
                all_results.values(), 
                key=lambda x: x['similarity'], 
                reverse=True
            )
            
            # Re-rank
            for i, r in enumerate(sorted_results[:top_k]):
                r['rank'] = i + 1
            
            return sorted_results[:top_k]
        
        return self.search(query, top_k=top_k)
    
    def get_caption(self, image_id: str) -> Optional[str]:
        """
        Get the caption for a specific image.
        
        Args:
            image_id: The image filename/ID
            
        Returns:
            Caption string or None if not found
        """
        try:
            result = self.collection.get(ids=[image_id], include=["documents"])
            if result['documents']:
                return result['documents'][0]
        except Exception:
            pass
        return None
    
    def similar_to_image(
        self,
        image_id: str,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Find images similar to a given image based on caption similarity.
        
        Args:
            image_id: The source image ID
            top_k: Number of similar images to return
            
        Returns:
            List of similar image results
        """
        # Get the caption for the source image
        caption = self.get_caption(image_id)
        
        if not caption:
            print(f"Image {image_id} not found in index")
            return []
        
        # Search using the caption
        results = self.search(caption, top_k=top_k + 1)
        
        # Remove the source image from results
        results = [r for r in results if r['id'] != image_id]
        
        # Re-rank
        for i, r in enumerate(results[:top_k]):
            r['rank'] = i + 1
        
        return results[:top_k]


def visualize_results(results: List[Dict], query: str, max_display: int = 5):
    """Print search results in a formatted way."""
    print("\n" + "="*70)
    print(f"Query: {query}")
    print("="*70)
    
    for i, result in enumerate(results[:max_display]):
        print(f"\n[{result['rank']}] {result['filename']}")
        print(f"    Similarity: {result['similarity']:.4f}")
        if 'caption' in result:
            caption_preview = result['caption'][:200] + "..." if len(result['caption']) > 200 else result['caption']
            print(f"    Caption: {caption_preview}")
        print(f"    Path: {result['path']}")
    
    if len(results) > max_display:
        print(f"\n... and {len(results) - max_display} more results")
    
    print("="*70)
