"""
Enhanced VLM Search Engine with:
- Caption entity extraction
- Keyword-based inverted index  
- Two-stage retrieval
- Semantic caching
"""

import os
import sys
import json
import numpy as np
from typing import List, Dict, Optional
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from .caption_processor import CaptionProcessor
from .keyword_index import KeywordIndex
from .caption_cache import CaptionCache
from .two_stage_vlm import VLMTwoStageRetriever
from .hierarchical_vlm import VLMHierarchicalIndex


class EnhancedVLMSearchEngine:
    """
    Enhanced VLM-based search engine with optimized retrieval.
    
    Features:
        - Caption entity extraction for structured search
        - Hierarchical index (Setting→Style→Color) for coarse filtering
        - Keyword-based inverted index for fast filtering
        - Two-stage retrieval for efficiency
        - Semantic caching for repeated queries
    """
    
    def __init__(
        self,
        chromadb_dir: str = "./approach4_vlm/vectordb-vlm",
        index_dir: str = "./enhanced_approach4/indices",
        collection_name: str = "fashion_captions",
        cache_size: int = 500,
        cache_threshold: float = 0.90
    ):
        """
        Initialize the enhanced VLM search engine.
        
        Args:
            chromadb_dir: Path to ChromaDB storage
            index_dir: Path to store enhanced indices
            collection_name: ChromaDB collection name
            cache_size: Maximum cache entries
            cache_threshold: Similarity threshold for cache hits
        """
        print("Initializing Enhanced VLM Search Engine...")
        
        self.chromadb_dir = chromadb_dir
        self.index_dir = index_dir
        self.collection_name = collection_name
        
        # Create index directory
        os.makedirs(index_dir, exist_ok=True)
        
        # Load text embedding model
        print("Loading text embedding model...")
        self.text_embedder = SentenceTransformer('all-MiniLM-L12-v2')
        
        # Initialize caption processor
        print("Initializing caption processor...")
        self.caption_processor = CaptionProcessor()
        
        # Connect to ChromaDB
        print("Connecting to ChromaDB...")
        self.client = chromadb.PersistentClient(
            path=chromadb_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self.collection = self.client.get_collection(name=collection_name)
        
        # Initialize enhanced indices
        print("Initializing enhanced indices...")
        self.keyword_index = KeywordIndex()
        self.hierarchical_index = VLMHierarchicalIndex()
        self.cache = CaptionCache(
            max_size=cache_size,
            similarity_threshold=cache_threshold
        )
        
        # Load cached data
        self.all_embeddings: Dict[str, np.ndarray] = {}
        self.all_metadata: Dict[str, Dict] = {}
        
        # Load or build indices
        self._load_indices()
        
        # Initialize retriever
        self.retriever = VLMTwoStageRetriever(
            keyword_index=self.keyword_index,
            hierarchical_index=self.hierarchical_index
        )
        
        print(f"Enhanced VLM Search Engine ready with {len(self.all_embeddings)} images")
    
    def _load_indices(self) -> None:
        """Load enhanced indices from disk or build from ChromaDB."""
        keyword_path = os.path.join(self.index_dir, "keyword_index.json")
        hier_path = os.path.join(self.index_dir, "hierarchical_index.json")
        cache_path = os.path.join(self.index_dir, "cache.json")
        embeddings_path = os.path.join(self.index_dir, "embeddings.npz")
        metadata_path = os.path.join(self.index_dir, "metadata.json")
        
        # Try to load existing indices
        if os.path.exists(keyword_path):
            try:
                self.keyword_index.load(keyword_path)
                print(f"  Loaded keyword index: {len(self.keyword_index)} docs")
            except Exception as e:
                print(f"  Warning: Could not load keyword index: {e}")
        
        if os.path.exists(hier_path):
            try:
                self.hierarchical_index.load(hier_path)
                print(f"  Loaded hierarchical index: {len(self.hierarchical_index)} docs")
            except Exception as e:
                print(f"  Warning: Could not load hierarchical index: {e}")
        
        if os.path.exists(cache_path):
            try:
                self.cache.load(cache_path)
                print(f"  Loaded cache: {len(self.cache)} entries")
            except Exception as e:
                print(f"  Warning: Could not load cache: {e}")
        
        if os.path.exists(embeddings_path):
            try:
                data = np.load(embeddings_path)
                for key in data.files:
                    self.all_embeddings[key] = data[key]
                print(f"  Loaded {len(self.all_embeddings)} embeddings")
            except Exception as e:
                print(f"  Warning: Could not load embeddings: {e}")
        
        if os.path.exists(metadata_path):
            try:
                with open(metadata_path, 'r') as f:
                    self.all_metadata = json.load(f)
                print(f"  Loaded {len(self.all_metadata)} metadata entries")
            except Exception as e:
                print(f"  Warning: Could not load metadata: {e}")
        
        # Build indices if empty
        if len(self.keyword_index) == 0:
            self._build_indices_from_chromadb()
    
    def _build_indices_from_chromadb(self) -> None:
        """Build enhanced indices from ChromaDB data."""
        print("Building enhanced indices from ChromaDB...")
        
        total = self.collection.count()
        if total == 0:
            print("  No data in ChromaDB")
            return
        
        batch_size = 100
        offset = 0
        
        while offset < total:
            results = self.collection.get(
                limit=batch_size,
                offset=offset,
                include=['embeddings', 'metadatas', 'documents']
            )
            
            for idx, doc_id in enumerate(results['ids']):
                metadata = results['metadatas'][idx]
                embedding = results['embeddings'][idx] if results['embeddings'] is not None else None
                caption = results['documents'][idx] if results['documents'] else ''
                
                # Store embedding
                if embedding is not None:
                    self.all_embeddings[doc_id] = np.array(embedding)
                
                # Store metadata with caption
                self.all_metadata[doc_id] = {
                    **metadata,
                    'caption': caption
                }
                
                # Process caption and add to keyword index
                if caption:
                    entities = self.caption_processor.process(caption)
                    self.keyword_index.add(
                        doc_id=doc_id,
                        colors=entities.colors,
                        clothing=entities.clothing,
                        styles=entities.styles,
                        settings=entities.settings,
                        keywords=entities.keywords,
                        caption=caption
                    )
            
            offset += batch_size
            print(f"  Processed {min(offset, total)}/{total} documents")
        
        # Save indices
        self._save_indices()
        print("  Enhanced indices built and saved")
    
    def _save_indices(self) -> None:
        """Save all indices to disk."""
        keyword_path = os.path.join(self.index_dir, "keyword_index.json")
        cache_path = os.path.join(self.index_dir, "cache.json")
        embeddings_path = os.path.join(self.index_dir, "embeddings.npz")
        metadata_path = os.path.join(self.index_dir, "metadata.json")
        
        self.keyword_index.save(keyword_path)
        self.cache.save(cache_path)
        np.savez_compressed(embeddings_path, **self.all_embeddings)
        
        with open(metadata_path, 'w') as f:
            json.dump(self.all_metadata, f)
    
    def search(
        self,
        query: str,
        top_k: int = 10,
        use_cache: bool = True,
        use_two_stage: bool = True,
        include_captions: bool = True
    ) -> Dict:
        """
        Search for images matching a natural language query.
        
        Args:
            query: Natural language search query
            top_k: Number of results to return
            use_cache: Whether to use semantic cache
            use_two_stage: Whether to use two-stage retrieval
            include_captions: Whether to include captions in results
            
        Returns:
            Dictionary with results and performance metrics
        """
        start_time = time.time()
        
        # Get query embedding
        query_embedding = self.text_embedder.encode(query)
        
        # Extract query keywords
        query_entities = self.caption_processor.process(query)
        query_keywords = self.caption_processor.to_search_terms(query_entities)
        
        # Check cache
        cache_hit = False
        if use_cache:
            cached_results = self.cache.get(query, query_embedding, query_keywords)
            if cached_results:
                cache_hit = True
                results = cached_results
        
        if not cache_hit:
            if use_two_stage and len(self.all_embeddings) > 0:
                # Two-stage retrieval
                results = self.retriever.retrieve(
                    query_keywords=query_keywords,
                    query_embedding=query_embedding,
                    all_embeddings=self.all_embeddings,
                    all_metadata=self.all_metadata,
                    top_k=top_k
                )
            else:
                # Direct ChromaDB search
                results = self._chromadb_search(
                    query_embedding=query_embedding,
                    top_k=top_k,
                    include_captions=include_captions
                )
            
            # Cache results
            if use_cache and results:
                self.cache.set(query, query_embedding, results, query_keywords)
        
        # Optionally remove captions
        if not include_captions:
            for r in results:
                r.pop('caption', None)
        
        total_time = time.time() - start_time
        
        return {
            'query': query,
            'parsed_keywords': query_keywords,
            'results': results,
            'performance': {
                'total_time_ms': total_time * 1000,
                'cache_hit': cache_hit,
                'retrieval_stats': self.retriever.get_performance_stats() if use_two_stage else {},
                'cache_stats': self.cache.get_stats()
            }
        }
    
    def _chromadb_search(
        self,
        query_embedding: np.ndarray,
        top_k: int,
        include_captions: bool
    ) -> List[Dict]:
        """Fallback: Direct ChromaDB search."""
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=top_k,
            include=['documents', 'metadatas', 'distances']
        )
        
        formatted = []
        if results['ids'] and results['ids'][0]:
            for i, doc_id in enumerate(results['ids'][0]):
                result = {
                    'rank': i + 1,
                    'id': doc_id,
                    'filename': results['metadatas'][0][i].get('filename', doc_id),
                    'path': results['metadatas'][0][i].get('path', ''),
                    'similarity': 1 - results['distances'][0][i],
                    'score': 1 - results['distances'][0][i]
                }
                
                if include_captions and results['documents']:
                    result['caption'] = results['documents'][0][i]
                
                formatted.append(result)
        
        return formatted
    
    def search_by_keywords(
        self,
        colors: Optional[List[str]] = None,
        clothing: Optional[List[str]] = None,
        styles: Optional[List[str]] = None,
        settings: Optional[List[str]] = None,
        top_k: int = 10
    ) -> List[Dict]:
        """
        Search using specific keywords.
        
        Args:
            colors: Color terms
            clothing: Clothing item terms
            styles: Style terms
            settings: Setting terms
            top_k: Number of results
            
        Returns:
            List of matching results
        """
        # Get candidates from keyword index
        candidates = self.keyword_index.query(
            colors=colors,
            clothing=clothing,
            styles=styles,
            settings=settings,
            mode='intersection'
        )
        
        if not candidates:
            candidates = self.keyword_index.query(
                colors=colors,
                clothing=clothing,
                styles=styles,
                settings=settings,
                mode='union'
            )
        
        # Format results
        results = []
        for doc_id in list(candidates)[:top_k]:
            metadata = self.all_metadata.get(doc_id, {})
            doc_data = self.keyword_index.get_doc_data(doc_id)
            
            results.append({
                'rank': len(results) + 1,
                'id': doc_id,
                'filename': metadata.get('filename', doc_id),
                'path': metadata.get('path', ''),
                'colors': doc_data.get('colors', []) if doc_data else [],
                'clothing': doc_data.get('clothing', []) if doc_data else [],
                'caption': metadata.get('caption', '')
            })
        
        return results
    
    def get_statistics(self) -> Dict:
        """Get engine statistics."""
        return {
            'total_images': len(self.all_embeddings),
            'chromadb_count': self.collection.count(),
            'keyword_index': self.keyword_index.get_statistics(),
            'cache': self.cache.get_stats()
        }
    
    def clear_cache(self) -> None:
        """Clear the semantic cache."""
        self.cache.clear()
        print("Cache cleared")
    
    def rebuild_indices(self) -> None:
        """Force rebuild of all indices."""
        self.keyword_index = KeywordIndex()
        self.all_embeddings = {}
        self.all_metadata = {}
        self._build_indices_from_chromadb()
    
    def save_state(self) -> None:
        """Save all indices and cache."""
        self._save_indices()
        print("State saved")


def visualize_results(response: Dict, max_display: int = 5):
    """Print search results."""
    query = response['query']
    results = response['results']
    perf = response['performance']
    
    print("\n" + "="*70)
    print(f"Query: {query}")
    print("="*70)
    print(f"Time: {perf['total_time_ms']:.2f}ms | Cache Hit: {perf['cache_hit']}")
    
    if 'retrieval_stats' in perf and perf['retrieval_stats']:
        stats = perf['retrieval_stats']
        print(f"Candidates: {stats.get('candidate_count', 'N/A')} | "
              f"Speedup: {stats.get('speedup_factor', 1):.1f}x")
    
    keywords = response.get('parsed_keywords', {})
    if any(keywords.values()):
        parts = []
        for k, v in keywords.items():
            if v and k != 'keywords':
                parts.append(f"{k}: {v}")
        if parts:
            print(f"Parsed: {', '.join(parts)}")
    
    print(f"\nTop {min(len(results), max_display)} Results:")
    print("-"*70)
    
    for result in results[:max_display]:
        print(f"\n[{result.get('rank', '?')}] {result['filename']}")
        print(f"    Score: {result.get('score', result.get('similarity', 0)):.4f}")
        if 'caption' in result and result['caption']:
            caption_preview = result['caption'][:150] + "..." if len(result['caption']) > 150 else result['caption']
            print(f"    Caption: {caption_preview}")
        print(f"    Path: {result['path']}")
    
    print("\n" + "="*70)
