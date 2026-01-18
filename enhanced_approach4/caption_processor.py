"""
Caption Processor for extracting structured entities from VLM captions.
Extracts colors, clothing items, styles, settings, and keywords.
"""

import re
from typing import Dict, List, Set, Tuple
from dataclasses import dataclass


# Color vocabulary
COLORS = {
    'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'black',
    'white', 'gray', 'grey', 'brown', 'beige', 'navy', 'maroon', 'burgundy',
    'teal', 'cyan', 'magenta', 'gold', 'silver', 'cream', 'ivory', 'tan',
    'khaki', 'olive', 'coral', 'salmon', 'turquoise', 'violet', 'lavender',
    'crimson', 'scarlet', 'indigo', 'charcoal', 'nude', 'blush', 'rust',
    'mustard', 'emerald', 'sapphire', 'aqua', 'mint', 'peach', 'rose'
}

# Color modifiers
COLOR_MODIFIERS = {'bright', 'dark', 'light', 'pastel', 'neon', 'vibrant', 'deep', 'pale', 'muted'}

# Clothing vocabulary
CLOTHING_ITEMS = {
    # Upper body
    'shirt', 'blouse', 'top', 't-shirt', 'tee', 'sweater', 'hoodie',
    'jacket', 'blazer', 'coat', 'cardigan', 'vest', 'tank', 'polo',
    'sweatshirt', 'pullover', 'turtleneck', 'crop top', 'tunic',
    # Lower body
    'pants', 'jeans', 'trousers', 'shorts', 'skirt', 'leggings', 'joggers',
    'sweatpants', 'capris', 'culottes',
    # Full body
    'dress', 'suit', 'jumpsuit', 'romper', 'gown', 'overalls', 'onesie',
    # Outerwear
    'raincoat', 'overcoat', 'parka', 'windbreaker', 'trench', 'poncho',
    'cape', 'shawl', 'bomber', 'denim jacket', 'leather jacket',
    # Accessories
    'tie', 'scarf', 'hat', 'cap', 'belt', 'watch', 'glasses', 'sunglasses',
    'bag', 'purse', 'backpack', 'handbag', 'clutch', 'necklace', 'bracelet',
    'earrings', 'ring', 'gloves', 'boots', 'sneakers', 'heels', 'sandals',
    'shoes', 'loafers', 'flats'
}

# Style vocabulary
STYLES = {
    'formal', 'casual', 'professional', 'business', 'sporty', 'athletic',
    'elegant', 'chic', 'trendy', 'vintage', 'classic', 'modern',
    'minimalist', 'bohemian', 'streetwear', 'preppy', 'relaxed',
    'smart', 'dressy', 'sophisticated', 'stylish', 'fashionable',
    'urban', 'edgy', 'boho', 'glamorous', 'retro', 'hipster'
}

# Setting/Environment vocabulary
SETTINGS = {
    'office', 'street', 'park', 'home', 'beach', 'restaurant', 'cafe',
    'gym', 'studio', 'mall', 'store', 'indoor', 'outdoor', 'urban',
    'city', 'nature', 'garden', 'rooftop', 'balcony', 'living room',
    'bedroom', 'kitchen', 'workplace', 'school', 'university', 'party',
    'wedding', 'event', 'meeting', 'interview', 'date', 'vacation'
}


@dataclass
class CaptionEntities:
    """Structured entities extracted from a caption."""
    colors: List[str]
    color_modifiers: List[Tuple[str, str]]  # (modifier, color) pairs
    clothing: List[str]
    styles: List[str]
    settings: List[str]
    keywords: List[str]
    raw_caption: str


class CaptionProcessor:
    """
    Process VLM captions to extract structured entities.
    
    Features:
        - Color extraction with modifiers
        - Clothing item detection
        - Style/vibe classification
        - Setting/environment detection
        - Keyword extraction for inverted index
    """
    
    def __init__(self):
        """Initialize the caption processor."""
        self.colors = COLORS
        self.color_modifiers = COLOR_MODIFIERS
        self.clothing = CLOTHING_ITEMS
        self.styles = STYLES
        self.settings = SETTINGS
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
    
    def _compile_patterns(self):
        """Compile regex patterns for entity extraction."""
        # Color with modifier pattern: "bright red", "dark blue"
        modifiers = '|'.join(self.color_modifiers)
        colors = '|'.join(self.colors)
        self.color_pattern = re.compile(
            rf'\b(({modifiers})\s+)?({colors})\b',
            re.IGNORECASE
        )
        
        # Clothing pattern
        clothing = '|'.join(sorted(self.clothing, key=len, reverse=True))
        self.clothing_pattern = re.compile(
            rf'\b({clothing})\b',
            re.IGNORECASE
        )
        
        # Style pattern
        styles = '|'.join(self.styles)
        self.style_pattern = re.compile(
            rf'\b({styles})\b',
            re.IGNORECASE
        )
        
        # Setting pattern
        settings = '|'.join(sorted(self.settings, key=len, reverse=True))
        self.setting_pattern = re.compile(
            rf'\b({settings})\b',
            re.IGNORECASE
        )
    
    def process(self, caption: str) -> CaptionEntities:
        """
        Process a caption and extract structured entities.
        
        Args:
            caption: Raw caption text
            
        Returns:
            CaptionEntities with extracted information
        """
        caption_lower = caption.lower()
        
        # Extract colors
        colors = []
        color_modifiers = []
        for match in self.color_pattern.finditer(caption_lower):
            modifier = match.group(2)
            color = match.group(3)
            colors.append(color)
            if modifier:
                color_modifiers.append((modifier, color))
        
        # Extract clothing items
        clothing = list(set(
            match.group(1).lower()
            for match in self.clothing_pattern.finditer(caption_lower)
        ))
        
        # Extract styles
        styles = list(set(
            match.group(1).lower()
            for match in self.style_pattern.finditer(caption_lower)
        ))
        
        # Extract settings
        settings = list(set(
            match.group(1).lower()
            for match in self.setting_pattern.finditer(caption_lower)
        ))
        
        # Generate searchable keywords
        keywords = self._extract_keywords(caption_lower)
        
        return CaptionEntities(
            colors=list(set(colors)),
            color_modifiers=color_modifiers,
            clothing=clothing,
            styles=styles,
            settings=settings,
            keywords=keywords,
            raw_caption=caption
        )
    
    def _extract_keywords(self, text: str) -> List[str]:
        """Extract searchable keywords from text."""
        # Remove common stop words
        stop_words = {
            'a', 'an', 'the', 'is', 'are', 'was', 'were', 'be', 'been',
            'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
            'would', 'could', 'should', 'may', 'might', 'must', 'shall',
            'can', 'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by',
            'from', 'as', 'into', 'through', 'during', 'before', 'after',
            'above', 'below', 'between', 'under', 'again', 'further',
            'then', 'once', 'here', 'there', 'when', 'where', 'why',
            'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some',
            'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
            'than', 'too', 'very', 'just', 'and', 'but', 'if', 'or',
            'because', 'until', 'while', 'this', 'that', 'these', 'those',
            'it', 'its'
        }
        
        # Tokenize
        words = re.findall(r'\b[a-z]{2,}\b', text.lower())
        
        # Filter and return unique keywords
        keywords = [w for w in words if w not in stop_words]
        
        # Include all entity types
        all_entities = (
            list(self.colors) + 
            list(self.clothing) + 
            list(self.styles) + 
            list(self.settings)
        )
        
        # Prioritize known entities
        entity_keywords = [w for w in keywords if w in all_entities]
        other_keywords = [w for w in keywords if w not in all_entities]
        
        # Return entity keywords first, then others (limited)
        return list(set(entity_keywords)) + list(set(other_keywords))[:20]
    
    def get_color_clothing_pairs(self, entities: CaptionEntities) -> List[Tuple[str, str]]:
        """
        Extract color-clothing pairs from entities.
        
        Returns:
            List of (color, clothing_item) tuples
        """
        pairs = []
        
        # If we have both colors and clothing, create pairs
        if entities.colors and entities.clothing:
            for color in entities.colors:
                for item in entities.clothing:
                    pairs.append((color, item))
        
        return pairs
    
    def to_search_terms(self, entities: CaptionEntities) -> Dict[str, List[str]]:
        """
        Convert entities to search terms for inverted index.
        
        Returns:
            Dictionary with term types as keys
        """
        return {
            'colors': entities.colors,
            'clothing': entities.clothing,
            'styles': entities.styles,
            'settings': entities.settings,
            'keywords': entities.keywords
        }
