"""
Keyword-based Inverted Index for VLM captions.
Maps extracted entities (colors, clothing, styles, settings) to image IDs.
"""

import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Optional


class KeywordIndex:
    """
    Inverted index mapping caption keywords to image IDs.
    
    Supports:
        - Colors: red, blue, black, etc.
        - Clothing: jacket, dress, shirt, etc.
        - Styles: formal, casual, sporty, etc.
        - Settings: office, outdoor, street, etc.
        - General keywords: any noun/adjective
    
    Usage:
        index = KeywordIndex()
        index.add("img_001", colors=["red"], clothing=["jacket"])
        results = index.query(colors=["red"], clothing=["jacket"])
    """
    
    def __init__(self):
        """Initialize empty keyword index."""
        # Separate indices by category
        self.color_index: Dict[str, Set[str]] = defaultdict(set)
        self.clothing_index: Dict[str, Set[str]] = defaultdict(set)
        self.style_index: Dict[str, Set[str]] = defaultdict(set)
        self.setting_index: Dict[str, Set[str]] = defaultdict(set)
        self.keyword_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Document metadata
        self.doc_data: Dict[str, Dict] = {}
        
        # All documents
        self.all_docs: Set[str] = set()
    
    def add(
        self,
        doc_id: str,
        colors: Optional[List[str]] = None,
        clothing: Optional[List[str]] = None,
        styles: Optional[List[str]] = None,
        settings: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        caption: Optional[str] = None
    ) -> None:
        """
        Add a document to the index.
        
        Args:
            doc_id: Unique document identifier
            colors: List of colors in the image
            clothing: List of clothing items
            styles: List of style descriptors
            settings: List of setting/environment terms
            keywords: List of general keywords
            caption: Full caption text
        """
        # Normalize all terms
        colors = [c.lower().strip() for c in (colors or []) if c]
        clothing = [c.lower().strip() for c in (clothing or []) if c]
        styles = [s.lower().strip() for s in (styles or []) if s]
        settings = [s.lower().strip() for s in (settings or []) if s]
        keywords = [k.lower().strip() for k in (keywords or []) if k]
        
        # Store doc data
        self.doc_data[doc_id] = {
            'colors': colors,
            'clothing': clothing,
            'styles': styles,
            'settings': settings,
            'keywords': keywords,
            'caption': caption
        }
        
        # Add to indices
        for color in colors:
            self.color_index[color].add(doc_id)
        
        for item in clothing:
            self.clothing_index[item].add(doc_id)
        
        for style in styles:
            self.style_index[style].add(doc_id)
        
        for setting in settings:
            self.setting_index[setting].add(doc_id)
        
        for keyword in keywords:
            self.keyword_index[keyword].add(doc_id)
        
        self.all_docs.add(doc_id)
    
    def query(
        self,
        colors: Optional[List[str]] = None,
        clothing: Optional[List[str]] = None,
        styles: Optional[List[str]] = None,
        settings: Optional[List[str]] = None,
        keywords: Optional[List[str]] = None,
        mode: str = 'intersection'
    ) -> Set[str]:
        """
        Query the index.
        
        Args:
            colors: Color terms to match
            clothing: Clothing terms to match
            styles: Style terms to match
            settings: Setting terms to match
            keywords: General keywords to match
            mode: 'intersection' (AND) or 'union' (OR)
            
        Returns:
            Set of matching document IDs
        """
        result_sets = []
        
        def query_index(index: Dict[str, Set[str]], terms: List[str]) -> Optional[Set[str]]:
            if not terms:
                return None
            
            terms = [t.lower().strip() for t in terms if t]
            matches = set()
            
            for term in terms:
                if term in index:
                    matches.update(index[term])
                else:
                    # Partial match
                    for key in index:
                        if term in key or key in term:
                            matches.update(index[key])
            
            return matches if matches else set()
        
        # Query each index
        if colors:
            result = query_index(self.color_index, colors)
            if result is not None:
                result_sets.append(result)
        
        if clothing:
            result = query_index(self.clothing_index, clothing)
            if result is not None:
                result_sets.append(result)
        
        if styles:
            result = query_index(self.style_index, styles)
            if result is not None:
                result_sets.append(result)
        
        if settings:
            result = query_index(self.setting_index, settings)
            if result is not None:
                result_sets.append(result)
        
        if keywords:
            result = query_index(self.keyword_index, keywords)
            if result is not None:
                result_sets.append(result)
        
        # Combine results
        if not result_sets:
            return self.all_docs.copy()
        
        if mode == 'intersection':
            result = result_sets[0]
            for s in result_sets[1:]:
                result = result.intersection(s)
            return result
        else:
            result = set()
            for s in result_sets:
                result = result.union(s)
            return result
    
    def query_text(self, query_text: str, mode: str = 'union') -> Set[str]:
        """
        Query using free-text (extracts keywords automatically).
        
        Args:
            query_text: Free-form query string
            mode: 'intersection' or 'union'
            
        Returns:
            Set of matching document IDs
        """
        # Extract words
        import re
        words = re.findall(r'\b[a-z]{2,}\b', query_text.lower())
        
        # Query each word
        matches = set()
        for word in words:
            for index in [self.color_index, self.clothing_index, 
                         self.style_index, self.setting_index, self.keyword_index]:
                if word in index:
                    if mode == 'intersection' and matches:
                        matches = matches.intersection(index[word])
                    else:
                        matches.update(index[word])
                else:
                    # Partial match
                    for key in index:
                        if word in key or key in word:
                            if mode == 'intersection' and matches:
                                matches = matches.intersection(index[key])
                            else:
                                matches.update(index[key])
        
        return matches
    
    def get_doc_data(self, doc_id: str) -> Optional[Dict]:
        """Get stored data for a document."""
        return self.doc_data.get(doc_id)
    
    def get_statistics(self) -> Dict:
        """Get index statistics."""
        return {
            'total_documents': len(self.all_docs),
            'num_colors': len(self.color_index),
            'num_clothing': len(self.clothing_index),
            'num_styles': len(self.style_index),
            'num_settings': len(self.setting_index),
            'num_keywords': len(self.keyword_index),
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
        """Save index to file."""
        data = {
            'color_index': {k: list(v) for k, v in self.color_index.items()},
            'clothing_index': {k: list(v) for k, v in self.clothing_index.items()},
            'style_index': {k: list(v) for k, v in self.style_index.items()},
            'setting_index': {k: list(v) for k, v in self.setting_index.items()},
            'keyword_index': {k: list(v) for k, v in self.keyword_index.items()},
            'doc_data': self.doc_data,
            'all_docs': list(self.all_docs)
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f)
    
    def load(self, filepath: str) -> None:
        """Load index from file."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.color_index = defaultdict(set)
        for k, v in data.get('color_index', {}).items():
            self.color_index[k] = set(v)
        
        self.clothing_index = defaultdict(set)
        for k, v in data.get('clothing_index', {}).items():
            self.clothing_index[k] = set(v)
        
        self.style_index = defaultdict(set)
        for k, v in data.get('style_index', {}).items():
            self.style_index[k] = set(v)
        
        self.setting_index = defaultdict(set)
        for k, v in data.get('setting_index', {}).items():
            self.setting_index[k] = set(v)
        
        self.keyword_index = defaultdict(set)
        for k, v in data.get('keyword_index', {}).items():
            self.keyword_index[k] = set(v)
        
        self.doc_data = data.get('doc_data', {})
        self.all_docs = set(data.get('all_docs', []))
    
    def __len__(self) -> int:
        return len(self.all_docs)
    
    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.all_docs
