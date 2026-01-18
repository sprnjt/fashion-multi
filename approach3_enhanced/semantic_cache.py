"""
Semantic Cache with LRU eviction and similarity-based matching.
Caches query results and returns cached results for semantically similar queries.
"""

import json
import os
import time
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, asdict


@dataclass
class CacheEntry:
    """Single cache entry with metadata."""
    query: str
    query_embedding: List[float]
    results: List[Dict]
    timestamp: float
    hit_count: int = 0


class SemanticCache:
    """
    LRU cache with semantic similarity matching.
    
    Instead of exact query matching, finds cached queries that are
    semantically similar (using embedding cosine similarity).
    
    Usage:
        cache = SemanticCache(max_size=1000, similarity_threshold=0.92)
        
        # Check cache before search
        cached = cache.get(query, query_embedding)
        if cached:
            return cached
        
        # After search, store in cache
        cache.set(query, query_embedding, results)
    """
    
    def __init__(
        self,
        max_size: int = 1000,
        similarity_threshold: float = 0.92,
        ttl_seconds: Optional[int] = None
    ):
        """
        Initialize the semantic cache.
        
        Args:
            max_size: Maximum number of entries to cache
            similarity_threshold: Minimum cosine similarity to consider a cache hit
            ttl_seconds: Time-to-live in seconds (None for no expiration)
        """
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        
        # LRU cache using OrderedDict
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        
        # Embeddings matrix for fast similarity computation
        self.embeddings: List[np.ndarray] = []
        self.embedding_keys: List[str] = []
        
        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'evictions': 0,
            'total_queries': 0
        }
    
    def get(
        self,
        query: str,
        query_embedding: np.ndarray
    ) -> Optional[List[Dict]]:
        """
        Get cached results for a query.
        
        Args:
            query: The search query string
            query_embedding: The query's embedding vector
            
        Returns:
            Cached results if found, None otherwise
        """
        self.stats['total_queries'] += 1
        
        if len(self.cache) == 0:
            self.stats['misses'] += 1
            return None
        
        # Normalize query embedding
        query_embedding = np.array(query_embedding)
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        # Check exact match first
        if query in self.cache:
            entry = self.cache[query]
            
            # Check TTL
            if self.ttl_seconds and (time.time() - entry.timestamp) > self.ttl_seconds:
                self._remove(query)
                self.stats['misses'] += 1
                return None
            
            # Move to end (most recently used)
            self.cache.move_to_end(query)
            entry.hit_count += 1
            self.stats['hits'] += 1
            return entry.results
        
        # Compute similarities with all cached embeddings
        if self.embeddings:
            embeddings_matrix = np.array(self.embeddings)
            similarities = np.dot(embeddings_matrix, query_norm)
            
            max_idx = np.argmax(similarities)
            max_similarity = similarities[max_idx]
            
            if max_similarity >= self.similarity_threshold:
                cache_key = self.embedding_keys[max_idx]
                entry = self.cache[cache_key]
                
                # Check TTL
                if self.ttl_seconds and (time.time() - entry.timestamp) > self.ttl_seconds:
                    self._remove(cache_key)
                    self.stats['misses'] += 1
                    return None
                
                # Move to end (most recently used)
                self.cache.move_to_end(cache_key)
                entry.hit_count += 1
                self.stats['hits'] += 1
                return entry.results
        
        self.stats['misses'] += 1
        return None
    
    def set(
        self,
        query: str,
        query_embedding: np.ndarray,
        results: List[Dict]
    ) -> None:
        """
        Store query results in cache.
        
        Args:
            query: The search query string
            query_embedding: The query's embedding vector
            results: The search results to cache
        """
        # Evict if at capacity
        while len(self.cache) >= self.max_size:
            self._evict_lru()
        
        # Normalize embedding
        query_embedding = np.array(query_embedding)
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        # Create entry
        entry = CacheEntry(
            query=query,
            query_embedding=query_norm.tolist(),
            results=results,
            timestamp=time.time(),
            hit_count=0
        )
        
        # Add to cache
        self.cache[query] = entry
        self.embeddings.append(query_norm)
        self.embedding_keys.append(query)
    
    def _remove(self, key: str) -> None:
        """Remove an entry from the cache."""
        if key in self.cache:
            del self.cache[key]
            
            # Remove from embeddings list
            if key in self.embedding_keys:
                idx = self.embedding_keys.index(key)
                self.embeddings.pop(idx)
                self.embedding_keys.pop(idx)
    
    def _evict_lru(self) -> None:
        """Evict the least recently used entry."""
        if self.cache:
            # Get the first (oldest) key
            oldest_key = next(iter(self.cache))
            self._remove(oldest_key)
            self.stats['evictions'] += 1
    
    def clear(self) -> None:
        """Clear the entire cache."""
        self.cache.clear()
        self.embeddings.clear()
        self.embedding_keys.clear()
    
    def get_stats(self) -> Dict:
        """Get cache statistics."""
        hit_rate = 0
        if self.stats['total_queries'] > 0:
            hit_rate = self.stats['hits'] / self.stats['total_queries']
        
        return {
            'size': len(self.cache),
            'max_size': self.max_size,
            'hits': self.stats['hits'],
            'misses': self.stats['misses'],
            'hit_rate': hit_rate,
            'evictions': self.stats['evictions'],
            'total_queries': self.stats['total_queries']
        }
    
    def get_cached_queries(self) -> List[str]:
        """Get list of all cached query strings."""
        return list(self.cache.keys())
    
    def save(self, filepath: str) -> None:
        """
        Save cache to disk.
        
        Args:
            filepath: Path to save the cache
        """
        data = {
            'entries': [
                {
                    'query': entry.query,
                    'query_embedding': entry.query_embedding,
                    'results': entry.results,
                    'timestamp': entry.timestamp,
                    'hit_count': entry.hit_count
                }
                for entry in self.cache.values()
            ],
            'stats': self.stats,
            'config': {
                'max_size': self.max_size,
                'similarity_threshold': self.similarity_threshold,
                'ttl_seconds': self.ttl_seconds
            }
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f)
    
    def load(self, filepath: str) -> None:
        """
        Load cache from disk.
        
        Args:
            filepath: Path to load the cache from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Restore config
        config = data.get('config', {})
        self.max_size = config.get('max_size', self.max_size)
        self.similarity_threshold = config.get('similarity_threshold', self.similarity_threshold)
        self.ttl_seconds = config.get('ttl_seconds', self.ttl_seconds)
        
        # Restore entries
        self.cache.clear()
        self.embeddings.clear()
        self.embedding_keys.clear()
        
        for entry_data in data.get('entries', []):
            entry = CacheEntry(
                query=entry_data['query'],
                query_embedding=entry_data['query_embedding'],
                results=entry_data['results'],
                timestamp=entry_data['timestamp'],
                hit_count=entry_data.get('hit_count', 0)
            )
            
            self.cache[entry.query] = entry
            self.embeddings.append(np.array(entry.query_embedding))
            self.embedding_keys.append(entry.query)
        
        # Restore stats
        self.stats = data.get('stats', self.stats)
    
    def __len__(self) -> int:
        """Return number of cached entries."""
        return len(self.cache)
    
    def __contains__(self, query: str) -> bool:
        """Check if exact query is in cache."""
        return query in self.cache
