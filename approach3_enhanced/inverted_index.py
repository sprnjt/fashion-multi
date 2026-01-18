"""
Inverted Index for fast attribute-based filtering.
Maps fashion attributes (colors, clothing types, styles) to image IDs.
"""

import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Optional, Union


class InvertedIndex:
    """
    Inverted index mapping attributes to image IDs.
    
    Supports:
        - Colors: red, blue, black, etc.
        - Clothing types: jacket, dress, shirt, etc.
        - Styles: formal, casual, sporty, etc.
        - Scenes: office, outdoor, street, etc.
    
    Usage:
        index = InvertedIndex()
        index.add("img_001", colors=["red", "black"], clothing=["jacket"])
        results = index.query(colors=["red"], clothing=["jacket"])  # Returns intersection
    """
    
    def __init__(self):
        """Initialize empty inverted index."""
        # Separate indices for different attribute types
        self.color_index: Dict[str, Set[str]] = defaultdict(set)
        self.clothing_index: Dict[str, Set[str]] = defaultdict(set)
        self.style_index: Dict[str, Set[str]] = defaultdict(set)
        self.scene_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Combined index for general terms
        self.general_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Document (image) to terms mapping for updates/deletes
        self.doc_terms: Dict[str, Dict[str, List[str]]] = {}
        
        # All indexed documents
        self.all_docs: Set[str] = set()
        
        # Statistics
        self.term_counts = defaultdict(int)
    
    def add(
        self,
        doc_id: str,
        colors: Optional[List[str]] = None,
        clothing: Optional[List[str]] = None,
        styles: Optional[List[str]] = None,
        scenes: Optional[List[str]] = None,
        general_terms: Optional[List[str]] = None
    ) -> None:
        """
        Add a document (image) to the inverted index.
        
        Args:
            doc_id: Unique document/image identifier
            colors: List of color terms
            clothing: List of clothing type terms
            styles: List of style terms
            scenes: List of scene terms
            general_terms: List of general searchable terms
        """
        # Normalize terms
        colors = [c.lower().strip() for c in (colors or []) if c]
        clothing = [c.lower().strip() for c in (clothing or []) if c]
        styles = [s.lower().strip() for s in (styles or []) if s]
        scenes = [s.lower().strip() for s in (scenes or []) if s]
        general_terms = [t.lower().strip() for t in (general_terms or []) if t]
        
        # Store document terms for potential updates
        self.doc_terms[doc_id] = {
            'colors': colors,
            'clothing': clothing,
            'styles': styles,
            'scenes': scenes,
            'general': general_terms
        }
        
        # Add to indices
        for color in colors:
            self.color_index[color].add(doc_id)
            self.general_index[color].add(doc_id)
            self.term_counts[color] += 1
        
        for item in clothing:
            self.clothing_index[item].add(doc_id)
            self.general_index[item].add(doc_id)
            self.term_counts[item] += 1
        
        for style in styles:
            self.style_index[style].add(doc_id)
            self.general_index[style].add(doc_id)
            self.term_counts[style] += 1
        
        for scene in scenes:
            self.scene_index[scene].add(doc_id)
            self.general_index[scene].add(doc_id)
            self.term_counts[scene] += 1
        
        for term in general_terms:
            self.general_index[term].add(doc_id)
            self.term_counts[term] += 1
        
        self.all_docs.add(doc_id)
    
    def remove(self, doc_id: str) -> bool:
        """
        Remove a document from the index.
        
        Args:
            doc_id: Document ID to remove
            
        Returns:
            True if document was found and removed
        """
        if doc_id not in self.doc_terms:
            return False
        
        terms = self.doc_terms[doc_id]
        
        # Remove from all indices
        for color in terms['colors']:
            self.color_index[color].discard(doc_id)
        for item in terms['clothing']:
            self.clothing_index[item].discard(doc_id)
        for style in terms['styles']:
            self.style_index[style].discard(doc_id)
        for scene in terms['scenes']:
            self.scene_index[scene].discard(doc_id)
        for term in terms['general']:
            self.general_index[term].discard(doc_id)
        
        del self.doc_terms[doc_id]
        self.all_docs.discard(doc_id)
        return True
    
    def query(
        self,
        colors: Optional[List[str]] = None,
        clothing: Optional[List[str]] = None,
        styles: Optional[List[str]] = None,
        scenes: Optional[List[str]] = None,
        general_terms: Optional[List[str]] = None,
        mode: str = 'intersection'
    ) -> Set[str]:
        """
        Query the inverted index.
        
        Args:
            colors: Color terms to match
            clothing: Clothing terms to match
            styles: Style terms to match
            scenes: Scene terms to match
            general_terms: General terms to match
            mode: 'intersection' (AND) or 'union' (OR)
            
        Returns:
            Set of matching document IDs
        """
        result_sets = []
        
        # Query each index type
        if colors:
            color_results = self._query_index(self.color_index, colors, mode)
            if color_results is not None:
                result_sets.append(color_results)
        
        if clothing:
            clothing_results = self._query_index(self.clothing_index, clothing, mode)
            if clothing_results is not None:
                result_sets.append(clothing_results)
        
        if styles:
            style_results = self._query_index(self.style_index, styles, mode)
            if style_results is not None:
                result_sets.append(style_results)
        
        if scenes:
            scene_results = self._query_index(self.scene_index, scenes, mode)
            if scene_results is not None:
                result_sets.append(scene_results)
        
        if general_terms:
            general_results = self._query_index(self.general_index, general_terms, mode)
            if general_results is not None:
                result_sets.append(general_results)
        
        # Combine results
        if not result_sets:
            return self.all_docs.copy()
        
        if mode == 'intersection':
            result = result_sets[0]
            for s in result_sets[1:]:
                result = result.intersection(s)
            return result
        else:  # union
            result = set()
            for s in result_sets:
                result = result.union(s)
            return result
    
    def _query_index(
        self,
        index: Dict[str, Set[str]],
        terms: List[str],
        mode: str
    ) -> Optional[Set[str]]:
        """Query a specific index with given terms."""
        terms = [t.lower().strip() for t in terms if t]
        if not terms:
            return None
        
        results = []
        for term in terms:
            if term in index:
                results.append(index[term])
            else:
                # Partial match
                partial_matches = set()
                for key in index:
                    if term in key or key in term:
                        partial_matches.update(index[key])
                if partial_matches:
                    results.append(partial_matches)
        
        if not results:
            return set()
        
        if mode == 'intersection':
            result = results[0]
            for s in results[1:]:
                result = result.intersection(s)
            return result
        else:
            result = set()
            for s in results:
                result = result.union(s)
            return result
    
    def query_general(self, terms: List[str], mode: str = 'intersection') -> Set[str]:
        """
        Query using general terms across all indices.
        
        Args:
            terms: List of search terms
            mode: 'intersection' or 'union'
            
        Returns:
            Set of matching document IDs
        """
        return self._query_index(self.general_index, terms, mode)
    
    def get_term_frequency(self, term: str) -> int:
        """Get the number of documents containing a term."""
        term = term.lower().strip()
        return len(self.general_index.get(term, set()))
    
    def get_all_terms(self) -> Dict[str, List[str]]:
        """Get all indexed terms by category."""
        return {
            'colors': list(self.color_index.keys()),
            'clothing': list(self.clothing_index.keys()),
            'styles': list(self.style_index.keys()),
            'scenes': list(self.scene_index.keys())
        }
    
    def get_statistics(self) -> Dict:
        """Get index statistics."""
        return {
            'total_documents': len(self.all_docs),
            'num_color_terms': len(self.color_index),
            'num_clothing_terms': len(self.clothing_index),
            'num_style_terms': len(self.style_index),
            'num_scene_terms': len(self.scene_index),
            'total_terms': len(self.general_index),
            'top_colors': dict(sorted(
                {k: len(v) for k, v in self.color_index.items()}.items(),
                key=lambda x: -x[1]
            )[:10]),
            'top_clothing': dict(sorted(
                {k: len(v) for k, v in self.clothing_index.items()}.items(),
                key=lambda x: -x[1]
            )[:10])
        }
    
    def save(self, filepath: str) -> None:
        """Save the inverted index to a JSON file."""
        data = {
            'color_index': {k: list(v) for k, v in self.color_index.items()},
            'clothing_index': {k: list(v) for k, v in self.clothing_index.items()},
            'style_index': {k: list(v) for k, v in self.style_index.items()},
            'scene_index': {k: list(v) for k, v in self.scene_index.items()},
            'general_index': {k: list(v) for k, v in self.general_index.items()},
            'doc_terms': self.doc_terms,
            'all_docs': list(self.all_docs)
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """Load the inverted index from a JSON file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.color_index = defaultdict(set)
        for k, v in data['color_index'].items():
            self.color_index[k] = set(v)
        
        self.clothing_index = defaultdict(set)
        for k, v in data['clothing_index'].items():
            self.clothing_index[k] = set(v)
        
        self.style_index = defaultdict(set)
        for k, v in data['style_index'].items():
            self.style_index[k] = set(v)
        
        self.scene_index = defaultdict(set)
        for k, v in data['scene_index'].items():
            self.scene_index[k] = set(v)
        
        self.general_index = defaultdict(set)
        for k, v in data['general_index'].items():
            self.general_index[k] = set(v)
        
        self.doc_terms = data['doc_terms']
        self.all_docs = set(data['all_docs'])
    
    def __len__(self) -> int:
        """Return number of indexed documents."""
        return len(self.all_docs)
    
    def __contains__(self, doc_id: str) -> bool:
        """Check if a document is in the index."""
        return doc_id in self.all_docs
