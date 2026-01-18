"""
Hierarchical Index for coarse-to-fine retrieval.
Organizes images into a 3-level hierarchy: Scene -> Style -> Color
"""

import json
import os
from collections import defaultdict
from typing import Dict, List, Set, Optional, Tuple
import numpy as np


class HierarchicalIndex:
    """
    Hierarchical index for fast pre-filtering.
    
    Structure:
        Level 1: Scene clusters (office, outdoor, street, etc.)
        Level 2: Style clusters (formal, casual, sporty, etc.)
        Level 3: Dominant color groups
    
    Usage:
        index = HierarchicalIndex()
        index.add_image("img_001", scene="office", style="formal", colors=["black", "white"])
        candidates = index.get_candidates(scene="office", style="formal", colors=["black"])
    """
    
    def __init__(self):
        """Initialize empty hierarchical index."""
        # Primary structure: scene -> style -> color -> set of image_ids
        self.hierarchy: Dict[str, Dict[str, Dict[str, Set[str]]]] = defaultdict(
            lambda: defaultdict(lambda: defaultdict(set))
        )
        
        # Flat indices for single-attribute queries
        self.scene_index: Dict[str, Set[str]] = defaultdict(set)
        self.style_index: Dict[str, Set[str]] = defaultdict(set)
        self.color_index: Dict[str, Set[str]] = defaultdict(set)
        
        # All image IDs
        self.all_images: Set[str] = set()
        
        # Statistics
        self.stats = {
            'total_images': 0,
            'scenes': set(),
            'styles': set(),
            'colors': set()
        }
    
    def add_image(
        self,
        image_id: str,
        scene: str,
        style: str,
        colors: List[str]
    ) -> None:
        """
        Add an image to the hierarchical index.
        
        Args:
            image_id: Unique identifier for the image
            scene: Primary scene classification
            style: Primary style classification
            colors: List of dominant colors
        """
        scene = scene.lower().strip()
        style = style.lower().strip()
        colors = [c.lower().strip() for c in colors if c]
        
        # Add to hierarchy
        for color in colors:
            self.hierarchy[scene][style][color].add(image_id)
        
        # Add to flat indices
        self.scene_index[scene].add(image_id)
        self.style_index[style].add(image_id)
        for color in colors:
            self.color_index[color].add(image_id)
        
        # Track all images
        self.all_images.add(image_id)
        
        # Update stats
        self.stats['total_images'] = len(self.all_images)
        self.stats['scenes'].add(scene)
        self.stats['styles'].add(style)
        self.stats['colors'].update(colors)
    
    def get_candidates(
        self,
        scene: Optional[str] = None,
        style: Optional[str] = None,
        colors: Optional[List[str]] = None,
        require_all_colors: bool = False
    ) -> Set[str]:
        """
        Get candidate image IDs matching the given criteria.
        
        Args:
            scene: Scene to filter by (optional)
            style: Style to filter by (optional)
            colors: Colors to filter by (optional)
            require_all_colors: If True, require all colors; else any color
            
        Returns:
            Set of matching image IDs
        """
        candidates = None
        
        # Filter by scene
        if scene:
            scene = scene.lower().strip()
            # Try exact match first, then partial match
            if scene in self.scene_index:
                candidates = self.scene_index[scene].copy()
            else:
                # Partial match
                for s_key in self.scene_index:
                    if scene in s_key or s_key in scene:
                        if candidates is None:
                            candidates = self.scene_index[s_key].copy()
                        else:
                            candidates.update(self.scene_index[s_key])
        
        # Filter by style
        if style:
            style = style.lower().strip()
            style_matches = set()
            if style in self.style_index:
                style_matches = self.style_index[style].copy()
            else:
                for st_key in self.style_index:
                    if style in st_key or st_key in style:
                        style_matches.update(self.style_index[st_key])
            
            if candidates is None:
                candidates = style_matches
            else:
                candidates = candidates.intersection(style_matches)
        
        # Filter by colors
        if colors:
            colors = [c.lower().strip() for c in colors if c]
            color_matches = set()
            
            for color in colors:
                if color in self.color_index:
                    if require_all_colors:
                        if not color_matches:
                            color_matches = self.color_index[color].copy()
                        else:
                            color_matches = color_matches.intersection(self.color_index[color])
                    else:
                        color_matches.update(self.color_index[color])
                else:
                    # Partial match for colors
                    for c_key in self.color_index:
                        if color in c_key or c_key in color:
                            color_matches.update(self.color_index[c_key])
            
            if candidates is None:
                candidates = color_matches
            else:
                candidates = candidates.intersection(color_matches)
        
        # Return all if no filters applied
        if candidates is None:
            return self.all_images.copy()
        
        return candidates
    
    def get_candidates_hierarchical(
        self,
        scene: str,
        style: str,
        color: str
    ) -> Set[str]:
        """
        Get candidates using the full hierarchy path.
        
        Args:
            scene: Scene classification
            style: Style classification
            color: Dominant color
            
        Returns:
            Set of matching image IDs
        """
        scene = scene.lower().strip()
        style = style.lower().strip()
        color = color.lower().strip()
        
        if scene in self.hierarchy:
            if style in self.hierarchy[scene]:
                if color in self.hierarchy[scene][style]:
                    return self.hierarchy[scene][style][color].copy()
        
        # Fall back to flat intersection
        return self.get_candidates(scene=scene, style=style, colors=[color])
    
    def get_statistics(self) -> Dict:
        """Get index statistics."""
        return {
            'total_images': len(self.all_images),
            'num_scenes': len(self.stats['scenes']),
            'num_styles': len(self.stats['styles']),
            'num_colors': len(self.stats['colors']),
            'scenes': list(self.stats['scenes']),
            'styles': list(self.stats['styles']),
            'colors': list(self.stats['colors']),
            'scene_distribution': {k: len(v) for k, v in self.scene_index.items()},
            'style_distribution': {k: len(v) for k, v in self.style_index.items()},
            'color_distribution': {k: len(v) for k, v in self.color_index.items()}
        }
    
    def save(self, filepath: str) -> None:
        """
        Save the index to a JSON file.
        
        Args:
            filepath: Path to save the index
        """
        # Convert sets to lists for JSON serialization
        data = {
            'hierarchy': {
                scene: {
                    style: {
                        color: list(ids)
                        for color, ids in colors.items()
                    }
                    for style, colors in styles.items()
                }
                for scene, styles in self.hierarchy.items()
            },
            'scene_index': {k: list(v) for k, v in self.scene_index.items()},
            'style_index': {k: list(v) for k, v in self.style_index.items()},
            'color_index': {k: list(v) for k, v in self.color_index.items()},
            'all_images': list(self.all_images),
            'stats': {
                'total_images': self.stats['total_images'],
                'scenes': list(self.stats['scenes']),
                'styles': list(self.stats['styles']),
                'colors': list(self.stats['colors'])
            }
        }
        
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load(self, filepath: str) -> None:
        """
        Load the index from a JSON file.
        
        Args:
            filepath: Path to load the index from
        """
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        # Reconstruct hierarchy
        self.hierarchy = defaultdict(lambda: defaultdict(lambda: defaultdict(set)))
        for scene, styles in data['hierarchy'].items():
            for style, colors in styles.items():
                for color, ids in colors.items():
                    self.hierarchy[scene][style][color] = set(ids)
        
        # Reconstruct flat indices
        self.scene_index = defaultdict(set)
        for k, v in data['scene_index'].items():
            self.scene_index[k] = set(v)
        
        self.style_index = defaultdict(set)
        for k, v in data['style_index'].items():
            self.style_index[k] = set(v)
        
        self.color_index = defaultdict(set)
        for k, v in data['color_index'].items():
            self.color_index[k] = set(v)
        
        self.all_images = set(data['all_images'])
        
        self.stats = {
            'total_images': data['stats']['total_images'],
            'scenes': set(data['stats']['scenes']),
            'styles': set(data['stats']['styles']),
            'colors': set(data['stats']['colors'])
        }
    
    def __len__(self) -> int:
        """Return number of indexed images."""
        return len(self.all_images)
    
    def __contains__(self, image_id: str) -> bool:
        """Check if an image is in the index."""
        return image_id in self.all_images
