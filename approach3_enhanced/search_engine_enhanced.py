"""
Enhanced Fashion Search Engine with:
- Hierarchical Indexing
- Inverted Index
- Two-Stage Retrieval
- Semantic Caching
"""

import os
import sys
import json
import numpy as np
from typing import List, Dict, Optional, Tuple
from PIL import Image

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb

from .hierarchical_index import HierarchicalIndex
from .inverted_index import InvertedIndex
from .semantic_cache import SemanticCache
from .two_stage_retrieval import TwoStageRetriever

# Import from main package
from indexer.feature_extractor import FeatureExtractor
from retriever.query_parser import QueryParser


class EnhancedSearchEngine:
    """
    Enhanced fashion search engine with optimized retrieval.
    
    Features:
        - Hierarchical indexing for coarse-to-fine filtering
        - Inverted index for fast attribute-based filtering
        - Two-stage retrieval for efficiency
        - Semantic caching for repeated query optimization
    """
    
    def __init__(
        self,
        persist_directory: str = "./vectordb",
        index_directory: str = "./approach3_enhanced/indices",
        collection_name: str = "fashion_images",
        cache_size: int = 500,
        cache_threshold: float = 0.92
    ):
        """
        Initialize the enhanced search engine.
        
        Args:
            persist_directory: Path to ChromaDB storage
            index_directory: Path to store enhanced indices
            collection_name: Name of the ChromaDB collection
            cache_size: Maximum size of semantic cache
            cache_threshold: Similarity threshold for cache hits
        """
        print("Initializing Enhanced Fashion Search Engine...")
        
        self.persist_directory = persist_directory
        self.index_directory = index_directory
        self.collection_name = collection_name
        
        # Ensure index directory exists
        os.makedirs(index_directory, exist_ok=True)
        
        # Load models
        print("Loading feature extractor...")
        self.feature_extractor = FeatureExtractor()
        self.query_parser = QueryParser()
        
        # Connect to ChromaDB
        print("Connecting to ChromaDB...")
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_collection(collection_name)
        
        # Initialize enhanced indices
        print("Initializing enhanced indices...")
        self.hierarchical_index = HierarchicalIndex()
        self.inverted_index = InvertedIndex()
        
        # Initialize semantic cache
        self.cache = SemanticCache(
            max_size=cache_size,
            similarity_threshold=cache_threshold
        )
        
        # Load cached embeddings and metadata
        self.all_embeddings: Dict[str, np.ndarray] = {}
        self.all_metadata: Dict[str, Dict] = {}
        
        # Try to load existing indices
        self._load_indices()
        
        # Initialize two-stage retriever
        self.retriever = TwoStageRetriever(
            hierarchical_index=self.hierarchical_index,
            inverted_index=self.inverted_index
        )
        
        print(f"Enhanced Search Engine initialized with {len(self.all_embeddings)} images")
    
    def _load_indices(self) -> None:
        """Load enhanced indices from disk if they exist."""
        hier_path = os.path.join(self.index_directory, "hierarchical_index.json")
        inv_path = os.path.join(self.index_directory, "inverted_index.json")
        cache_path = os.path.join(self.index_directory, "semantic_cache.json")
        embeddings_path = os.path.join(self.index_directory, "embeddings.npz")
        metadata_path = os.path.join(self.index_directory, "metadata.json")
        
        # Load hierarchical index
        if os.path.exists(hier_path):
            try:
                self.hierarchical_index.load(hier_path)
                print(f"  Loaded hierarchical index: {len(self.hierarchical_index)} images")
            except Exception as e:
                print(f"  Warning: Could not load hierarchical index: {e}")
        
        # Load inverted index
        if os.path.exists(inv_path):
            try:
                self.inverted_index.load(inv_path)
                print(f"  Loaded inverted index: {len(self.inverted_index)} images")
            except Exception as e:
                print(f"  Warning: Could not load inverted index: {e}")
        
        # Load semantic cache
        if os.path.exists(cache_path):
            try:
                self.cache.load(cache_path)
                print(f"  Loaded semantic cache: {len(self.cache)} entries")
            except Exception as e:
                print(f"  Warning: Could not load semantic cache: {e}")
        
        # Load embeddings
        if os.path.exists(embeddings_path):
            try:
                data = np.load(embeddings_path)
                for key in data.files:
                    self.all_embeddings[key] = data[key]
                print(f"  Loaded {len(self.all_embeddings)} embeddings")
            except Exception as e:
                print(f"  Warning: Could not load embeddings: {e}")
        
        # Load metadata
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    self.all_metadata = json.load(f)
                print(f"  Loaded {len(self.all_metadata)} metadata entries")
            except Exception as e:
                print(f"  Warning: Could not load metadata: {e}")
        
        # If indices are empty, build them from ChromaDB
        if len(self.hierarchical_index) == 0 or len(self.inverted_index) == 0:
            self._build_indices_from_chromadb()
    
    def _build_indices_from_chromadb(self) -> None:
        """Build enhanced indices from existing ChromaDB data."""
        print("Building enhanced indices from ChromaDB...")
        
        # Get all data from ChromaDB
        total = self.collection.count()
        if total == 0:
            print("  No data in ChromaDB, indices will be empty")
            return
        
        # Fetch in batches
        batch_size = 500
        offset = 0
        
        while offset < total:
            results = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=['embeddings', 'metadatas']
            )
            
            for idx, img_id in enumerate(results['ids']):
                metadata = results['metadatas'][idx]
                embedding = results['embeddings'][idx] if results['embeddings'] is not None else None
                
                # Store embedding
                if embedding is not None:
                    self.all_embeddings[img_id] = np.array(embedding)
                
                # Store metadata
                self.all_metadata[img_id] = metadata
                
                # Add to hierarchical index
                scene = metadata.get('scene', 'unknown')
                style = metadata.get('style', 'unknown')
                colors = metadata.get('colors', '').split(', ')
                
                self.hierarchical_index.add_image(
                    image_id=img_id,
                    scene=scene,
                    style=style,
                    colors=[c for c in colors if c]
                )
                
                # Add to inverted index
                self.inverted_index.add(
                    doc_id=img_id,
                    colors=[c for c in colors if c],
                    styles=[style] if style else None,
                    scenes=[scene] if scene else None
                )
            
            offset += batch_size
            print(f"  Processed {min(offset, total)}/{total} images")
        
        # Save indices
        self._save_indices()
        print("  Enhanced indices built and saved")
    
    def _save_indices(self) -> None:
        """Save enhanced indices to disk."""
        hier_path = os.path.join(self.index_directory, "hierarchical_index.json")
        inv_path = os.path.join(self.index_directory, "inverted_index.json")
        cache_path = os.path.join(self.index_directory, "semantic_cache.json")
        embeddings_path = os.path.join(self.index_directory, "embeddings.npz")
        metadata_path = os.path.join(self.index_directory, "metadata.json")
        
        self.hierarchical_index.save(hier_path)
        self.inverted_index.save(inv_path)
        self.cache.save(cache_path)
        
        # Save embeddings as compressed numpy
        np.savez_compressed(embeddings_path, **self.all_embeddings)
        
        # Save metadata
        with open(metadata_path, 'w') as f:
            json.dump(self.all_metadata, f)
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        use_cache: bool = True,
        use_two_stage: bool = True,
        color_weight: float = 0.3,
        scene_weight: float = 0.2
    ) -> Dict:
        """
        Search for images matching a natural language query.
        
        Args:
            query: Natural language search query
            top_k: Number of results to return
            use_cache: Whether to use semantic cache
            use_two_stage: Whether to use two-stage retrieval
            color_weight: Weight for color matching
            scene_weight: Weight for scene matching
            
        Returns:
            Dictionary with results and performance metrics
        """
        import time
        start_time = time.time()
        
        # Parse query
        parsed = self.query_parser.parse(query)
        
        # Check cache for EXACT match first (before expensive embedding)
        cache_hit = False
        results = None
        if use_cache and query in self.cache:
            cached_results = self.cache.cache[query]
            if cached_results:
                cache_hit = True
                results = cached_results.results
                self.cache.cache.move_to_end(query)
                cached_results.hit_count += 1
                self.cache.stats['hits'] += 1
                self.cache.stats['total_queries'] += 1
        
        if not cache_hit:
            # Only compute embedding if cache miss
            query_embedding = self.feature_extractor.extract_text_embedding(query)
            
            # Check semantic cache (similarity-based)
            if use_cache:
                cached_results = self.cache.get(query, query_embedding)
                if cached_results:
                    cache_hit = True
                    results = cached_results
        
        if not cache_hit:
            if use_two_stage and len(self.all_embeddings) > 0:
                # Use two-stage retrieval
                results = self.retriever.retrieve(
                    parsed_query=parsed,
                    all_embeddings=self.all_embeddings,
                    all_metadata=self.all_metadata,
                    query_embedding=query_embedding,
                    top_k=top_k,
                    color_weight=color_weight,
                    scene_weight=scene_weight
                )
            else:
                # Fallback to ChromaDB direct search
                results = self._chromadb_search(
                    query_embedding=query_embedding,
                    parsed_query=parsed,
                    top_k=top_k,
                    color_weight=color_weight,
                    scene_weight=scene_weight
                )
            
            # Cache results
            if use_cache and results:
                self.cache.set(query, query_embedding, results)
        
        total_time = time.time() - start_time
        
        # Get performance stats
        retrieval_stats = self.retriever.get_performance_stats() if use_two_stage else {}
        cache_stats = self.cache.get_stats()
        
        return {
            'query': query,
            'parsed_query': parsed,
            'results': results,
            'performance': {
                'total_time_ms': total_time * 1000,
                'cache_hit': cache_hit,
                'retrieval_stats': retrieval_stats,
                'cache_stats': cache_stats
            }
        }
    
    def _chromadb_search(
        self,
        query_embedding: np.ndarray,
        parsed_query: Dict,
        top_k: int,
        color_weight: float,
        scene_weight: float
    ) -> List[Dict]:
        """Fallback search using ChromaDB directly."""
        n_candidates = top_k * 3
        
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=n_candidates,
            include=['metadatas', 'distances', 'embeddings']
        )
        
        query_colors = set(parsed_query.get('colors', []))
        query_environments = set(parsed_query.get('environments', []))
        query_styles = set(parsed_query.get('styles', []))
        
        final_results = []
        for idx, (img_id, metadata, distance) in enumerate(zip(
            results['ids'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            clip_score = 1 - distance
            
            # Color matching
            image_colors = set(metadata.get('colors', '').lower().split(', '))
            if query_colors:
                color_matches = len(query_colors.intersection(image_colors))
                color_score = color_matches / len(query_colors)
            else:
                color_score = 0
            
            # Scene matching
            image_scene = metadata.get('scene', '').lower()
            image_style = metadata.get('style', '').lower()
            
            scene_score = 0
            for env in query_environments:
                if env in image_scene:
                    scene_score = 1.0
                    break
            
            for style in query_styles:
                if style in image_style:
                    scene_score = max(scene_score, 1.0)
                    break
            
            # Final score
            clip_weight = 1 - color_weight - scene_weight
            final_score = (
                clip_weight * clip_score +
                color_weight * color_score +
                scene_weight * scene_score
            )
            
            final_results.append({
                'id': img_id,
                'path': metadata.get('path', ''),
                'filename': metadata.get('filename', ''),
                'score': final_score,
                'clip_score': clip_score,
                'color_score': color_score,
                'scene_score': scene_score,
                'scene': metadata.get('scene', 'unknown'),
                'style': metadata.get('style', 'unknown'),
                'colors': metadata.get('colors', '')
            })
        
        final_results.sort(key=lambda x: x['score'], reverse=True)
        return final_results[:top_k]
    
    def search_by_image(
        self,
        image_path: str,
        top_k: int = 10
    ) -> List[Dict]:
        """Find similar images given an input image."""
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
    
    def get_statistics(self) -> Dict:
        """Get comprehensive statistics about the search engine."""
        return {
            'total_images': len(self.all_embeddings),
            'chromadb_count': self.collection.count(),
            'hierarchical_index': self.hierarchical_index.get_statistics(),
            'inverted_index': self.inverted_index.get_statistics(),
            'cache': self.cache.get_stats()
        }
    
    def clear_cache(self) -> None:
        """Clear the semantic cache."""
        self.cache.clear()
        print("Semantic cache cleared")
    
    def rebuild_indices(self) -> None:
        """Force rebuild of all enhanced indices."""
        self.hierarchical_index = HierarchicalIndex()
        self.inverted_index = InvertedIndex()
        self.all_embeddings = {}
        self.all_metadata = {}
        self._build_indices_from_chromadb()
    
    def save_state(self) -> None:
        """Save all indices and cache to disk."""
        self._save_indices()
        print("All indices and cache saved")


def visualize_results(search_response: Dict, max_display: int = 5):
    """Print search results in a formatted way."""
    query = search_response['query']
    results = search_response['results']
    perf = search_response['performance']
    
    print(f"\n{'='*70}")
    print(f"Query: {query}")
    print(f"{'='*70}")
    print(f"Time: {perf['total_time_ms']:.2f}ms | Cache Hit: {perf['cache_hit']}")
    
    if 'retrieval_stats' in perf and perf['retrieval_stats']:
        stats = perf['retrieval_stats']
        print(f"Candidates: {stats.get('candidate_count', 'N/A')} | "
              f"Speedup: {stats.get('speedup_factor', 1):.1f}x")
    
    print(f"\nTop {min(len(results), max_display)} Results:")
    print("-" * 70)
    
    for i, result in enumerate(results[:max_display], 1):
        print(f"\n{i}. {result['filename']}")
        print(f"   Score: {result['score']:.4f} | CLIP: {result['clip_score']:.4f} | "
              f"Color: {result.get('color_score', 0):.2f} | Scene: {result.get('scene_score', 0):.2f}")
        print(f"   Scene: {result['scene']} | Colors: {result['colors']}")
        print(f"   Path: {result['path']}")
    
    print(f"\n{'='*70}")
