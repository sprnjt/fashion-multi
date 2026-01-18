"""
Caption-aware Semantic Cache for VLM retrieval.
LRU cache with semantic similarity matching for query results.
"""

import json
import os
import time
import numpy as np
from collections import OrderedDict
from typing import Dict, List, Optional, Any
from dataclasses import dataclass


@dataclass
class CacheEntry:
    """Cache entry with query data and results."""
    query: str
    query_embedding: List[float]
    parsed_keywords: Dict[str, List[str]]
    results: List[Dict]
    timestamp: float
    hit_count: int = 0


class CaptionCache:
    """
    Semantic cache for VLM caption-based retrieval.
    
    Features:
        - LRU eviction policy
        - Semantic similarity matching using text embeddings
        - Keyword-based cache lookup
        - TTL support for cache expiration
    
    Usage:
        cache = CaptionCache(max_size=500, similarity_threshold=0.90)
        
        # Check cache
        cached = cache.get(query, query_embedding)
        if cached:
            return cached
        
        # Store result
        cache.set(query, query_embedding, results, keywords)
    """
    
    def __init__(
        self,
        max_size: int = 500,
        similarity_threshold: float = 0.90,
        ttl_seconds: Optional[int] = None
    ):
        """
        Initialize the caption cache.
        
        Args:
            max_size: Maximum number of cached entries
            similarity_threshold: Minimum similarity for cache hit
            ttl_seconds: Time-to-live in seconds (None = no expiry)
        """
        self.max_size = max_size
        self.similarity_threshold = similarity_threshold
        self.ttl_seconds = ttl_seconds
        
        # LRU cache
        self.cache: OrderedDict[str, CacheEntry] = OrderedDict()
        
        # Embeddings for similarity search
        self.embeddings: List[np.ndarray] = []
        self.embedding_keys: List[str] = []
        
        # Keyword-based lookup index
        self.keyword_lookup: Dict[str, List[str]] = {}
        
        # Statistics
        self.stats = {
            'hits': 0,
            'misses': 0,
            'semantic_hits': 0,
            'keyword_hits': 0,
            'evictions': 0,
            'total_queries': 0
        }
    
    def get(
        self,
        query: str,
        query_embedding: np.ndarray,
        keywords: Optional[Dict[str, List[str]]] = None
    ) -> Optional[List[Dict]]:
        """
        Get cached results for a query.
        
        Args:
            query: The search query string
            query_embedding: Query embedding vector
            keywords: Extracted keywords from query
            
        Returns:
            Cached results if found, None otherwise
        """
        self.stats['total_queries'] += 1
        
        if len(self.cache) == 0:
            self.stats['misses'] += 1
            return None
        
        # 1. Check exact match
        if query in self.cache:
            entry = self.cache[query]
            if self._is_valid(entry):
                self.cache.move_to_end(query)
                entry.hit_count += 1
                self.stats['hits'] += 1
                return entry.results
            else:
                self._remove(query)
        
        # 2. Check keyword-based match
        if keywords:
            keyword_match = self._find_keyword_match(keywords)
            if keyword_match:
                entry = self.cache[keyword_match]
                if self._is_valid(entry):
                    self.cache.move_to_end(keyword_match)
                    entry.hit_count += 1
                    self.stats['hits'] += 1
                    self.stats['keyword_hits'] += 1
                    return entry.results
        
        # 3. Check semantic similarity
        if self.embeddings:
            query_embedding = np.array(query_embedding)
            query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
            
            embeddings_matrix = np.array(self.embeddings)
            similarities = np.dot(embeddings_matrix, query_norm)
            
            max_idx = np.argmax(similarities)
            max_similarity = similarities[max_idx]
            
            if max_similarity >= self.similarity_threshold:
                cache_key = self.embedding_keys[max_idx]
                entry = self.cache[cache_key]
                
                if self._is_valid(entry):
                    self.cache.move_to_end(cache_key)
                    entry.hit_count += 1
                    self.stats['hits'] += 1
                    self.stats['semantic_hits'] += 1
                    return entry.results
        
        self.stats['misses'] += 1
        return None
    
    def set(
        self,
        query: str,
        query_embedding: np.ndarray,
        results: List[Dict],
        keywords: Optional[Dict[str, List[str]]] = None
    ) -> None:
        """
        Store query results in cache.
        
        Args:
            query: The search query string
            query_embedding: Query embedding vector
            results: Search results to cache
            keywords: Extracted keywords from query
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
            parsed_keywords=keywords or {},
            results=results,
            timestamp=time.time(),
            hit_count=0
        )
        
        # Add to cache
        self.cache[query] = entry
        self.embeddings.append(query_norm)
        self.embedding_keys.append(query)
        
        # Add to keyword lookup
        if keywords:
            self._add_keyword_lookup(query, keywords)
    
    def _is_valid(self, entry: CacheEntry) -> bool:
        """Check if cache entry is still valid (not expired)."""
        if self.ttl_seconds is None:
            return True
        return (time.time() - entry.timestamp) < self.ttl_seconds
    
    def _find_keyword_match(self, keywords: Dict[str, List[str]]) -> Optional[str]:
        """Find cached query with matching keywords."""
        # Create keyword signature
        all_keywords = []
        for category, terms in keywords.items():
            all_keywords.extend(terms)
        
        if not all_keywords:
            return None
        
        # Look for matches
        for keyword in all_keywords:
            if keyword in self.keyword_lookup:
                candidates = self.keyword_lookup[keyword]
                for candidate in candidates:
                    if candidate in self.cache:
                        entry = self.cache[candidate]
                        # Check keyword overlap
                        entry_keywords = []
                        for terms in entry.parsed_keywords.values():
                            entry_keywords.extend(terms)
                        
                        overlap = len(set(all_keywords) & set(entry_keywords))
                        if overlap >= min(2, len(all_keywords)):
                            return candidate
        
        return None
    
    def _add_keyword_lookup(self, query: str, keywords: Dict[str, List[str]]) -> None:
        """Add keywords to lookup index."""
        for category, terms in keywords.items():
            for term in terms:
                if term not in self.keyword_lookup:
                    self.keyword_lookup[term] = []
                if query not in self.keyword_lookup[term]:
                    self.keyword_lookup[term].append(query)
    
    def _remove(self, key: str) -> None:
        """Remove an entry from cache."""
        if key in self.cache:
            del self.cache[key]
            
            if key in self.embedding_keys:
                idx = self.embedding_keys.index(key)
                self.embeddings.pop(idx)
                self.embedding_keys.pop(idx)
    
    def _evict_lru(self) -> None:
        """Evict least recently used entry."""
        if self.cache:
            oldest_key = next(iter(self.cache))
            self._remove(oldest_key)
            self.stats['evictions'] += 1
    
    def clear(self) -> None:
        """Clear the cache."""
        self.cache.clear()
        self.embeddings.clear()
        self.embedding_keys.clear()
        self.keyword_lookup.clear()
    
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
            'semantic_hits': self.stats['semantic_hits'],
            'keyword_hits': self.stats['keyword_hits'],
            'hit_rate': hit_rate,
            'evictions': self.stats['evictions'],
            'total_queries': self.stats['total_queries']
        }
    
    def get_cached_queries(self) -> List[str]:
        """Get list of cached queries."""
        return list(self.cache.keys())
    
    def save(self, filepath: str) -> None:
        """Save cache to disk."""
        data = {
            'entries': [
                {
                    'query': entry.query,
                    'query_embedding': entry.query_embedding,
                    'parsed_keywords': entry.parsed_keywords,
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
        """Load cache from disk."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Restore config
        config = data.get('config', {})
        self.max_size = config.get('max_size', self.max_size)
        self.similarity_threshold = config.get('similarity_threshold', self.similarity_threshold)
        self.ttl_seconds = config.get('ttl_seconds', self.ttl_seconds)
        
        # Clear and restore entries
        self.clear()
        
        for entry_data in data.get('entries', []):
            entry = CacheEntry(
                query=entry_data['query'],
                query_embedding=entry_data['query_embedding'],
                parsed_keywords=entry_data.get('parsed_keywords', {}),
                results=entry_data['results'],
                timestamp=entry_data['timestamp'],
                hit_count=entry_data.get('hit_count', 0)
            )
            
            self.cache[entry.query] = entry
            self.embeddings.append(np.array(entry.query_embedding))
            self.embedding_keys.append(entry.query)
            
            if entry.parsed_keywords:
                self._add_keyword_lookup(entry.query, entry.parsed_keywords)
        
        self.stats = data.get('stats', self.stats)
    
    def __len__(self) -> int:
        return len(self.cache)
    
    def __contains__(self, query: str) -> bool:
        return query in self.cache
