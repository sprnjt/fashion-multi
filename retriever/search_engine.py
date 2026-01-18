"""
Fashion search engine with hybrid retrieval using
CLIP embeddings + color matching + scene filtering.
"""

import chromadb
import numpy as np
import json
from typing import List, Dict, Optional, Tuple
from PIL import Image
import os

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indexer.feature_extractor import FeatureExtractor
from retriever.query_parser import QueryParser


class FashionSearchEngine:
    """Hybrid search engine for fashion images."""
    
    def __init__(
        self,
        persist_directory: str = "./vectordb",
        collection_name: str = "fashion_images"
    ):
        """
        Initialize the search engine.
        
        Args:
            persist_directory: Path to ChromaDB storage
            collection_name: Name of the collection
        """
        print("Initializing Fashion Search Engine...")
        
        # Load models
        self.feature_extractor = FeatureExtractor()
        self.query_parser = QueryParser()
        
        # Connect to ChromaDB
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_collection(collection_name)
        
        print(f"Connected to collection with {self.collection.count()} images")
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        use_reranking: bool = True,
        color_weight: float = 0.3,
        scene_weight: float = 0.2
    ) -> List[Dict]:
        """
        Search for images matching a natural language query.
        
        Args:
            query: Natural language search query
            top_k: Number of results to return
            use_reranking: Whether to apply re-ranking
            color_weight: Weight for color matching in re-ranking
            scene_weight: Weight for scene matching in re-ranking
            
        Returns:
            List of result dictionaries with image info and scores
        """
        # Parse the query
        parsed = self.query_parser.parse(query)
        print(f"Query type: {parsed['query_type']}")
        print(f"Detected colors: {parsed['colors']}")
        print(f"Detected clothing: {parsed['clothing']}")
        print(f"Detected environments: {parsed['environments']}")
        
        # Generate search prompts
        search_prompts = self.query_parser.generate_search_prompts(parsed)
        print(f"Using {len(search_prompts)} search prompts")
        
        # Get more candidates for re-ranking
        n_candidates = top_k * 3 if use_reranking else top_k
        
        # Search with multiple prompts and combine scores
        all_results = {}
        
        for prompt in search_prompts:
            # Get text embedding
            query_embedding = self.feature_extractor.extract_text_embedding(prompt)
            
            # Search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=n_candidates,
                include=['metadatas', 'distances', 'embeddings']
            )
            
            # Aggregate scores
            for idx, (img_id, metadata, distance) in enumerate(zip(
                results['ids'][0],
                results['metadatas'][0],
                results['distances'][0]
            )):
                similarity = 1 - distance  # Convert distance to similarity
                
                if img_id not in all_results:
                    all_results[img_id] = {
                        'id': img_id,
                        'metadata': metadata,
                        'clip_scores': [],
                        'embedding': results['embeddings'][0][idx] if results['embeddings'] else None
                    }
                all_results[img_id]['clip_scores'].append(similarity)
        
        # Calculate final CLIP score (max of all prompt scores)
        for img_id in all_results:
            scores = all_results[img_id]['clip_scores']
            all_results[img_id]['clip_score'] = max(scores)
        
        # Apply re-ranking if enabled
        if use_reranking:
            results_list = list(all_results.values())
            results_list = self._rerank_results(
                results_list, 
                parsed,
                color_weight=color_weight,
                scene_weight=scene_weight
            )
        else:
            results_list = sorted(
                all_results.values(),
                key=lambda x: x['clip_score'],
                reverse=True
            )
        
        # Format final results
        final_results = []
        for r in results_list[:top_k]:
            final_results.append({
                'id': r['id'],
                'path': r['metadata'].get('path', ''),
                'filename': r['metadata'].get('filename', ''),
                'score': r.get('final_score', r['clip_score']),
                'clip_score': r['clip_score'],
                'scene': r['metadata'].get('scene', 'unknown'),
                'style': r['metadata'].get('style', 'unknown'),
                'colors': r['metadata'].get('colors', ''),
                'color_score': r.get('color_score', 0),
                'scene_score': r.get('scene_score', 0)
            })
        
        return final_results
    
    def _rerank_results(
        self,
        results: List[Dict],
        parsed_query: Dict,
        color_weight: float = 0.3,
        scene_weight: float = 0.2
    ) -> List[Dict]:
        """
        Re-rank results based on color and scene matching.
        
        Args:
            results: Initial search results
            parsed_query: Parsed query dictionary
            color_weight: Weight for color matching
            scene_weight: Weight for scene matching
            
        Returns:
            Re-ranked results list
        """
        query_colors = set(parsed_query['colors'])
        query_environments = set(parsed_query['environments'])
        query_styles = set(parsed_query['styles'])
        
        for result in results:
            metadata = result['metadata']
            
            # Color matching score
            image_colors = set(metadata.get('colors', '').lower().split(', '))
            if query_colors:
                color_matches = len(query_colors.intersection(image_colors))
                result['color_score'] = color_matches / len(query_colors)
            else:
                result['color_score'] = 0
            
            # Scene/environment matching score
            image_scene = metadata.get('scene', '').lower()
            image_style = metadata.get('style', '').lower()
            
            scene_score = 0
            if query_environments:
                for env in query_environments:
                    if env in image_scene:
                        scene_score += 1
                scene_score /= len(query_environments)
            
            style_score = 0
            if query_styles:
                for style in query_styles:
                    if style in image_style:
                        style_score += 1
                style_score /= len(query_styles)
            
            result['scene_score'] = max(scene_score, style_score)
            
            # Calculate final score
            clip_weight = 1 - color_weight - scene_weight
            result['final_score'] = (
                clip_weight * result['clip_score'] +
                color_weight * result['color_score'] +
                scene_weight * result['scene_score']
            )
        
        # Sort by final score
        results.sort(key=lambda x: x['final_score'], reverse=True)
        
        return results
    
    def search_by_image(
        self,
        image_path: str,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Find similar images given an input image.
        
        Args:
            image_path: Path to query image
            top_k: Number of results to return
            
        Returns:
            List of similar images
        """
        image = Image.open(image_path).convert('RGB')
        query_embedding = self.feature_extractor.extract_image_embedding(image)
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=['metadatas', 'distances']
        )
        
        final_results = []
        for img_id, metadata, distance in zip(
            results['ids'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            final_results.append({
                'id': img_id,
                'path': metadata.get('path', ''),
                'filename': metadata.get('filename', ''),
                'score': 1 - distance,
                'scene': metadata.get('scene', 'unknown'),
                'colors': metadata.get('colors', '')
            })
        
        return final_results


def visualize_results(results: List[Dict], query: str, max_display: int = 5):
    """Print search results in a formatted way."""
    print(f"\n{'='*60}")
    print(f"Query: {query}")
    print(f"{'='*60}")
    
    for i, result in enumerate(results[:max_display], 1):
        print(f"\n{i}. {result['filename']}")
        print(f"   Score: {result['score']:.4f} (CLIP: {result['clip_score']:.4f})")
        print(f"   Scene: {result['scene']}")
        print(f"   Colors: {result['colors']}")
        print(f"   Path: {result['path']}")
    
    print(f"\n{'='*60}")
