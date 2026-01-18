"""
Hierarchical Index for VLM Caption-Based Retrieval.
Uses extracted entities: Setting → Style → Color hierarchy.
"""

import json
import os
from typing import Dict, List, Set, Optional
from collections import defaultdict


class VLMHierarchicalIndex:
    """
    Three-level hierarchical index for VLM caption-based retrieval.
    
    Hierarchy:
        Level 1: Setting (outdoor, indoor, studio, etc.)
        Level 2: Style (casual, formal, elegant, etc.)
        Level 3: Color (red, blue, black, etc.)
    
    This allows efficient coarse-to-fine filtering based on
    entities extracted from VLM captions.
    
    Usage:
        index = VLMHierarchicalIndex()
        
        # Add documents
        index.add("img1", setting="outdoor", style="casual", colors=["red", "blue"])
        
        # Query
        candidates = index.get_candidates(setting="outdoor", style="casual")
    """
    
    def __init__(self):
        """Initialize the hierarchical index."""
        # Level 1: Setting → Set of doc IDs
        self.setting_index: Dict[str, Set[str]] = defaultdict(set)
        
        # Level 2: (Setting, Style) → Set of doc IDs
        self.setting_style_index: Dict[tuple, Set[str]] = defaultdict(set)
        
        # Level 3: (Setting, Style, Color) → Set of doc IDs
        self.full_index: Dict[tuple, Set[str]] = defaultdict(set)
        
        # Reverse lookup: doc_id → (setting, style, colors)
        self.doc_metadata: Dict[str, Dict] = {}
        
        # All documents
        self.all_docs: Set[str] = set()
    
    def add(
        self,
        doc_id: str,
        setting: str = "unknown",
        style: str = "unknown",
        colors: Optional[List[str]] = None
    ) -> None:
        """
        Add a document to the hierarchical index.
        
        Args:
            doc_id: Document identifier
            setting: Setting/environment (outdoor, indoor, studio, etc.)
            style: Style category (casual, formal, elegant, etc.)
            colors: List of color terms
        """
        colors = colors or []
        
        # Normalize
        setting = setting.lower().strip() if setting else "unknown"
        style = style.lower().strip() if style else "unknown"
        colors = [c.lower().strip() for c in colors if c]
        
        # Add to all docs
        self.all_docs.add(doc_id)
        
        # Level 1: Setting
        self.setting_index[setting].add(doc_id)
        
        # Level 2: Setting + Style
        self.setting_style_index[(setting, style)].add(doc_id)
        
        # Level 3: Full hierarchy for each color
        if colors:
            for color in colors:
                self.full_index[(setting, style, color)].add(doc_id)
        else:
            self.full_index[(setting, style, "unknown")].add(doc_id)
        
        # Store metadata
        self.doc_metadata[doc_id] = {
            'setting': setting,
            'style': style,
            'colors': colors
        }
    
    def get_candidates(
        self,
        setting: Optional[str] = None,
        style: Optional[str] = None,
        colors: Optional[List[str]] = None,
        max_candidates: int = 500
    ) -> Set[str]:
        """
        Get candidate documents based on hierarchical filtering.
        
        The filtering is done in order:
        1. If setting specified, filter by setting
        2. If style specified, filter by setting+style
        3. If colors specified, filter by setting+style+color
        
        Args:
            setting: Setting to filter by
            style: Style to filter by
            colors: Colors to filter by
            max_candidates: Maximum candidates to return
            
        Returns:
            Set of candidate document IDs
        """
        candidates = self.all_docs.copy()
        
        # Normalize inputs
        setting = setting.lower().strip() if setting else None
        style = style.lower().strip() if style else None
        colors = [c.lower().strip() for c in colors] if colors else None
        
        # Level 1: Filter by setting
        if setting:
            setting_candidates = set()
            # Try exact match first
            if setting in self.setting_index:
                setting_candidates = self.setting_index[setting].copy()
            else:
                # Try partial match
                for s, docs in self.setting_index.items():
                    if setting in s or s in setting:
                        setting_candidates.update(docs)
            
            if setting_candidates:
                candidates = candidates.intersection(setting_candidates)
        
        # Level 2: Filter by style
        if style and len(candidates) > max_candidates:
            style_candidates = set()
            
            if setting:
                key = (setting, style)
                if key in self.setting_style_index:
                    style_candidates = self.setting_style_index[key].copy()
            else:
                # Search across all settings for this style
                for (s, st), docs in self.setting_style_index.items():
                    if st == style or style in st or st in style:
                        style_candidates.update(docs)
            
            if style_candidates:
                candidates = candidates.intersection(style_candidates)
        
        # Level 3: Filter by colors
        if colors and len(candidates) > max_candidates:
            color_candidates = set()
            
            for color in colors:
                for key, docs in self.full_index.items():
                    if len(key) == 3 and key[2] == color:
                        # Check if matches setting/style constraints
                        if setting and key[0] != setting:
                            continue
                        if style and key[1] != style:
                            continue
                        color_candidates.update(docs)
            
            if color_candidates:
                candidates = candidates.intersection(color_candidates)
        
        # Limit candidates
        if len(candidates) > max_candidates:
            candidates = set(list(candidates)[:max_candidates])
        
        return candidates
    
    def get_by_setting(self, setting: str) -> Set[str]:
        """Get all documents with a specific setting."""
        setting = setting.lower().strip()
        return self.setting_index.get(setting, set()).copy()
    
    def get_by_style(self, style: str) -> Set[str]:
        """Get all documents with a specific style."""
        style = style.lower().strip()
        result = set()
        for (s, st), docs in self.setting_style_index.items():
            if st == style:
                result.update(docs)
        return result
    
    def get_by_color(self, color: str) -> Set[str]:
        """Get all documents with a specific color."""
        color = color.lower().strip()
        result = set()
        for key, docs in self.full_index.items():
            if len(key) == 3 and key[2] == color:
                result.update(docs)
        return result
    
    def get_doc_metadata(self, doc_id: str) -> Optional[Dict]:
        """Get metadata for a document."""
        return self.doc_metadata.get(doc_id)
    
    def get_statistics(self) -> Dict:
        """Get index statistics."""
        settings = set(self.setting_index.keys())
        styles = set(st for (_, st) in self.setting_style_index.keys())
        colors = set(c for key in self.full_index.keys() if len(key) == 3 for c in [key[2]])
        
        setting_dist = {s: len(docs) for s, docs in self.setting_index.items()}
        style_dist = {}
        for (_, st), docs in self.setting_style_index.items():
            style_dist[st] = style_dist.get(st, 0) + len(docs)
        
        return {
            'total_documents': len(self.all_docs),
            'num_settings': len(settings),
            'num_styles': len(styles),
            'num_colors': len(colors),
            'settings': sorted(settings),
            'styles': sorted(styles),
            'top_settings': dict(sorted(setting_dist.items(), key=lambda x: -x[1])[:10]),
            'top_styles': dict(sorted(style_dist.items(), key=lambda x: -x[1])[:10])
        }
    
    def save(self, filepath: str) -> None:
        """Save index to disk."""
        data = {
            'setting_index': {k: list(v) for k, v in self.setting_index.items()},
            'setting_style_index': {
                f"{k[0]}|{k[1]}": list(v) 
                for k, v in self.setting_style_index.items()
            },
            'full_index': {
                f"{k[0]}|{k[1]}|{k[2]}": list(v) 
                for k, v in self.full_index.items()
            },
            'doc_metadata': self.doc_metadata,
            'all_docs': list(self.all_docs)
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f)
    
    def load(self, filepath: str) -> None:
        """Load index from disk."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        self.setting_index = defaultdict(set)
        for k, v in data.get('setting_index', {}).items():
            self.setting_index[k] = set(v)
        
        self.setting_style_index = defaultdict(set)
        for k, v in data.get('setting_style_index', {}).items():
            parts = k.split('|')
            if len(parts) == 2:
                self.setting_style_index[(parts[0], parts[1])] = set(v)
        
        self.full_index = defaultdict(set)
        for k, v in data.get('full_index', {}).items():
            parts = k.split('|')
            if len(parts) == 3:
                self.full_index[(parts[0], parts[1], parts[2])] = set(v)
        
        self.doc_metadata = data.get('doc_metadata', {})
        self.all_docs = set(data.get('all_docs', []))
    
    def __len__(self) -> int:
        return len(self.all_docs)
    
    def __contains__(self, doc_id: str) -> bool:
        return doc_id in self.all_docs
