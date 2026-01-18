"""
Two-Stage Retrieval for VLM-based search.
Stage 1: Fast keyword-based candidate filtering
Stage 2: Precise embedding similarity ranking
"""

import numpy as np
from typing import List, Dict, Set, Optional
import time


class VLMTwoStageRetriever:
    """
    Two-stage retrieval optimized for caption-based search.
    
    Stage 1 (Candidate Generation):
        - Use hierarchical index for coarse filtering (setting→style→color)
        - Use keyword index to pre-filter by extracted entities
        - Fast set operations to narrow candidates
    
    Stage 2 (Precise Ranking):
        - Compute embedding similarity only on candidates
        - Re-rank with keyword matching bonus
    """
    
    def __init__(
        self,
        keyword_index,
        hierarchical_index=None,
        max_candidates: int = 300,
        min_candidates: int = 30,
        keyword_bonus: float = 0.1
    ):
        """
        Initialize the retriever.
        
        Args:
            keyword_index: KeywordIndex instance
            hierarchical_index: VLMHierarchicalIndex instance (optional)
            max_candidates: Maximum candidates for stage 2
            min_candidates: Minimum candidates (expand if fewer)
            keyword_bonus: Score bonus for keyword matches
        """
        self.keyword_index = keyword_index
        self.hierarchical_index = hierarchical_index
        self.max_candidates = max_candidates
        self.min_candidates = min_candidates
        self.keyword_bonus = keyword_bonus
        
        # Performance tracking
        self.last_stage1_time = 0
        self.last_stage2_time = 0
        self.last_candidate_count = 0
        self.last_hier_candidates = 0
    
    def retrieve(
        self,
        query_keywords: Dict[str, List[str]],
        query_embedding: np.ndarray,
        all_embeddings: Dict[str, np.ndarray],
        all_metadata: Dict[str, Dict],
        top_k: int = 10
    ) -> List[Dict]:
        """
        Perform two-stage retrieval.
        
        Args:
            query_keywords: Extracted keywords from query
            query_embedding: Query embedding vector
            all_embeddings: Dict of doc_id -> embedding
            all_metadata: Dict of doc_id -> metadata
            top_k: Number of results to return
            
        Returns:
            List of result dictionaries
        """
        # Stage 1: Candidate Generation
        start_time = time.time()
        candidates = self._stage1_candidate_generation(query_keywords)
        self.last_stage1_time = time.time() - start_time
        self.last_candidate_count = len(candidates)
        
        # Expand if too few
        if len(candidates) < self.min_candidates:
            candidates = self._expand_candidates(query_keywords, candidates)
        
        # Stage 2: Precise Ranking
        start_time = time.time()
        results = self._stage2_precise_ranking(
            candidates=candidates,
            query_keywords=query_keywords,
            query_embedding=query_embedding,
            all_embeddings=all_embeddings,
            all_metadata=all_metadata,
            top_k=top_k
        )
        self.last_stage2_time = time.time() - start_time
        
        return results
    
    def _stage1_candidate_generation(
        self,
        query_keywords: Dict[str, List[str]]
    ) -> Set[str]:
        """
        Generate candidates using hierarchical and keyword index.
        
        Args:
            query_keywords: Dict with colors, clothing, styles, settings, keywords
            
        Returns:
            Set of candidate document IDs
        """
        candidates = set()
        
        # Extract all query terms
        colors = query_keywords.get('colors', [])
        clothing = query_keywords.get('clothing', [])
        styles = query_keywords.get('styles', [])
        settings = query_keywords.get('settings', [])
        
        # Step 1: Use hierarchical index for coarse filtering
        if self.hierarchical_index and (settings or styles or colors):
            hier_candidates = self.hierarchical_index.get_candidates(
                setting=settings[0] if settings else None,
                style=styles[0] if styles else None,
                colors=colors if colors else None,
                max_candidates=self.max_candidates
            )
            self.last_hier_candidates = len(hier_candidates)
            candidates.update(hier_candidates)
        
        # Step 2: Refine with keyword index
        if colors or clothing:
            specific_candidates = self.keyword_index.query(
                colors=colors if colors else None,
                clothing=clothing if clothing else None,
                mode='intersection' if (colors and clothing) else 'union'
            )
            if candidates:
                # Intersect with hierarchical results
                candidates = candidates.intersection(specific_candidates) or candidates
            else:
                candidates.update(specific_candidates)
        
        # Step 3: Style/setting from keyword index
        if styles or settings:
            context_candidates = self.keyword_index.query(
                styles=styles if styles else None,
                settings=settings if settings else None,
                mode='union'
            )
            
            if candidates:
                refined = candidates.intersection(context_candidates)
                if refined:
                    candidates = refined
            else:
                candidates = context_candidates
        
        # Step 4: Fallback to general keywords
        if not candidates:
            keywords = query_keywords.get('keywords', [])
            if keywords:
                candidates = self.keyword_index.query(keywords=keywords[:5], mode='union')
        
        # Limit candidates
        if len(candidates) > self.max_candidates:
            candidates = set(list(candidates)[:self.max_candidates])
        
        return candidates
    
    def _expand_candidates(
        self,
        query_keywords: Dict[str, List[str]],
        current_candidates: Set[str]
    ) -> Set[str]:
        """Expand candidates if too few found."""
        expanded = current_candidates.copy()
        
        # Try relaxing constraints
        colors = query_keywords.get('colors', [])
        clothing = query_keywords.get('clothing', [])
        
        if colors and len(expanded) < self.min_candidates:
            color_only = self.keyword_index.query(colors=colors, mode='union')
            expanded.update(color_only)
        
        if clothing and len(expanded) < self.min_candidates:
            clothing_only = self.keyword_index.query(clothing=clothing, mode='union')
            expanded.update(clothing_only)
        
        # If still not enough, return all
        if len(expanded) < self.min_candidates:
            expanded = self.keyword_index.all_docs.copy()
        
        return expanded
    
    def _stage2_precise_ranking(
        self,
        candidates: Set[str],
        query_keywords: Dict[str, List[str]],
        query_embedding: np.ndarray,
        all_embeddings: Dict[str, np.ndarray],
        all_metadata: Dict[str, Dict],
        top_k: int
    ) -> List[Dict]:
        """
        Stage 2: Precise ranking using embeddings.
        
        Args:
            candidates: Set of candidate doc IDs
            query_keywords: Query keywords
            query_embedding: Query embedding
            all_embeddings: All document embeddings
            all_metadata: All document metadata
            top_k: Number of results
            
        Returns:
            Ranked results
        """
        if not candidates:
            return []
        
        # Normalize query embedding
        query_embedding = np.array(query_embedding)
        query_norm = query_embedding / (np.linalg.norm(query_embedding) + 1e-8)
        
        # Compute scores for candidates
        results = []
        query_terms = set()
        for terms in query_keywords.values():
            query_terms.update(t.lower() for t in terms)
        
        for doc_id in candidates:
            if doc_id not in all_embeddings:
                continue
            
            embedding = all_embeddings[doc_id]
            metadata = all_metadata.get(doc_id, {})
            
            # Embedding similarity
            embedding = np.array(embedding)
            embedding_norm = embedding / (np.linalg.norm(embedding) + 1e-8)
            similarity = float(np.dot(query_norm, embedding_norm))
            
            # Keyword matching bonus
            doc_data = self.keyword_index.get_doc_data(doc_id)
            if doc_data:
                doc_terms = set()
                for key in ['colors', 'clothing', 'styles', 'settings']:
                    doc_terms.update(t.lower() for t in doc_data.get(key, []))
                
                keyword_overlap = len(query_terms & doc_terms)
                keyword_score = min(keyword_overlap * self.keyword_bonus, 0.3)
            else:
                keyword_score = 0
            
            # Final score
            final_score = similarity + keyword_score
            
            results.append({
                'id': doc_id,
                'filename': metadata.get('filename', doc_id),
                'path': metadata.get('path', ''),
                'similarity': similarity,
                'keyword_score': keyword_score,
                'score': final_score,
                'caption': metadata.get('caption', '')
            })
        
        # Sort by score
        results.sort(key=lambda x: x['score'], reverse=True)
        
        # Add rank
        for i, r in enumerate(results[:top_k]):
            r['rank'] = i + 1
        
        return results[:top_k]
    
    def get_performance_stats(self) -> Dict:
        """Get performance statistics."""
        return {
            'stage1_time_ms': self.last_stage1_time * 1000,
            'stage2_time_ms': self.last_stage2_time * 1000,
            'total_time_ms': (self.last_stage1_time + self.last_stage2_time) * 1000,
            'candidate_count': self.last_candidate_count,
            'speedup_factor': len(self.keyword_index) / max(1, self.last_candidate_count)
        }
