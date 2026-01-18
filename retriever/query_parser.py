"""
Query parser for natural language fashion search queries.
Extracts structured information from free-form text.
"""

import re
from typing import Dict, List, Set


# Color keywords
COLORS = {
    'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'black', 
    'white', 'gray', 'grey', 'brown', 'beige', 'navy', 'maroon', 'burgundy',
    'teal', 'cyan', 'magenta', 'gold', 'silver', 'cream', 'ivory', 'tan',
    'khaki', 'olive', 'coral', 'salmon', 'turquoise', 'violet', 'lavender',
    'bright', 'dark', 'light', 'pastel', 'neon', 'vibrant'
}

# Clothing type keywords
CLOTHING_TYPES = {
    # Upper body
    'shirt', 'blouse', 'top', 't-shirt', 'tee', 'sweater', 'hoodie', 
    'jacket', 'blazer', 'coat', 'cardigan', 'vest', 'tank', 'polo',
    'button-down', 'button down', 'sweatshirt', 'pullover', 'turtleneck',
    # Lower body
    'pants', 'jeans', 'trousers', 'shorts', 'skirt', 'leggings',
    # Full body
    'dress', 'suit', 'jumpsuit', 'romper', 'gown', 'outfit',
    # Outerwear
    'raincoat', 'overcoat', 'parka', 'windbreaker', 'trench',
    # Accessories
    'tie', 'scarf', 'hat', 'cap', 'belt', 'watch', 'glasses',
    # General
    'attire', 'wear', 'clothing', 'garment', 'fashion'
}

# Environment/place keywords
ENVIRONMENTS = {
    'office', 'street', 'park', 'home', 'beach', 'restaurant', 'cafe',
    'gym', 'studio', 'mall', 'store', 'indoor', 'outdoor', 'urban', 
    'city', 'nature', 'garden', 'backyard', 'room', 'building',
    'sidewalk', 'road', 'pathway', 'bench', 'modern', 'professional',
    'formal', 'casual', 'business', 'workplace', 'interior', 'exterior'
}

# Style/vibe keywords
STYLES = {
    'formal', 'casual', 'professional', 'business', 'sporty', 'athletic',
    'elegant', 'chic', 'trendy', 'vintage', 'classic', 'modern', 
    'minimalist', 'bohemian', 'streetwear', 'preppy', 'relaxed',
    'smart', 'dressy', 'weekend', 'everyday', 'work', 'party',
    'sophisticated', 'stylish', 'fashionable'
}


class QueryParser:
    """Parse natural language queries into structured components."""
    
    def __init__(self):
        """Initialize the query parser."""
        self.colors = COLORS
        self.clothing_types = CLOTHING_TYPES
        self.environments = ENVIRONMENTS
        self.styles = STYLES
    
    def parse(self, query: str) -> Dict:
        """
        Parse a natural language query into structured components.
        
        Args:
            query: Natural language search query
            
        Returns:
            Dictionary with extracted components
        """
        query_lower = query.lower()
        words = set(re.findall(r'\b\w+\b', query_lower))
        
        # Extract colors
        found_colors = self._extract_with_context(query_lower, self.colors)
        
        # Extract clothing types
        found_clothing = self._extract_matches(words, self.clothing_types)
        
        # Extract environments
        found_environments = self._extract_matches(words, self.environments)
        
        # Extract styles
        found_styles = self._extract_matches(words, self.styles)
        
        # Detect compositional queries (AND/with patterns)
        is_compositional = self._detect_compositional(query_lower)
        
        # Extract color-clothing pairs for compositional queries
        color_clothing_pairs = self._extract_color_clothing_pairs(query_lower)
        
        return {
            'original_query': query,
            'colors': list(found_colors),
            'clothing': list(found_clothing),
            'environments': list(found_environments),
            'styles': list(found_styles),
            'is_compositional': is_compositional,
            'color_clothing_pairs': color_clothing_pairs,
            'query_type': self._determine_query_type(
                found_colors, found_clothing, found_environments, found_styles
            )
        }
    
    def _extract_matches(self, words: Set[str], keyword_set: Set[str]) -> Set[str]:
        """Extract matching keywords from words."""
        return words.intersection(keyword_set)
    
    def _extract_with_context(self, text: str, keywords: Set[str]) -> Set[str]:
        """Extract keywords with surrounding context."""
        found = set()
        for keyword in keywords:
            if keyword in text:
                found.add(keyword)
        return found
    
    def _detect_compositional(self, query: str) -> bool:
        """Detect if query is compositional (multiple attributes to match)."""
        patterns = [
            r'\band\b', r'\bwith\b', r'\bwearing\b.*\band\b',
            r'\bplus\b', r'\balso\b', r'\bboth\b'
        ]
        for pattern in patterns:
            if re.search(pattern, query):
                return True
        return False
    
    def _extract_color_clothing_pairs(self, query: str) -> List[tuple]:
        """Extract color-clothing pairs from query."""
        pairs = []
        
        # Pattern: color + clothing (e.g., "red shirt", "blue pants")
        for color in self.colors:
            for clothing in self.clothing_types:
                pattern = rf'\b{color}\s+{clothing}\b'
                if re.search(pattern, query):
                    pairs.append((color, clothing))
        
        return pairs
    
    def _determine_query_type(
        self, 
        colors: Set[str], 
        clothing: Set[str], 
        environments: Set[str], 
        styles: Set[str]
    ) -> str:
        """Determine the primary type of query."""
        has_colors = len(colors) > 0
        has_clothing = len(clothing) > 0
        has_environment = len(environments) > 0
        has_style = len(styles) > 0
        
        # Determine query type based on what's present
        if has_colors and has_clothing and has_environment:
            return 'complex_semantic'
        elif has_environment and (has_clothing or has_style):
            return 'contextual'
        elif has_colors and has_clothing:
            return 'attribute_specific'
        elif has_style:
            return 'style_inference'
        elif has_colors:
            return 'color_based'
        elif has_clothing:
            return 'clothing_based'
        else:
            return 'general'
    
    def generate_search_prompts(self, parsed_query: Dict) -> List[str]:
        """
        Generate multiple search prompts for better retrieval.
        
        Args:
            parsed_query: Output from parse() method
            
        Returns:
            List of search prompts to use for retrieval
        """
        prompts = [parsed_query['original_query']]
        
        # Add variations based on parsed components
        colors = parsed_query['colors']
        clothing = parsed_query['clothing']
        environments = parsed_query['environments']
        styles = parsed_query['styles']
        
        # Color + clothing combinations
        for color in colors[:2]:
            for item in clothing[:2]:
                prompts.append(f"a person wearing a {color} {item}")
        
        # Environment-based prompts
        for env in environments[:2]:
            if clothing:
                prompts.append(f"a person in {env} wearing {clothing[0] if clothing else 'clothes'}")
        
        # Style-based prompts
        for style in styles[:2]:
            prompts.append(f"a person in {style} outfit")
        
        # Compositional prompts
        if parsed_query['is_compositional'] and parsed_query['color_clothing_pairs']:
            for color, item in parsed_query['color_clothing_pairs']:
                prompts.append(f"person wearing {color} {item}")
        
        # Remove duplicates while preserving order
        seen = set()
        unique_prompts = []
        for p in prompts:
            if p.lower() not in seen:
                seen.add(p.lower())
                unique_prompts.append(p)
        
        return unique_prompts[:5]  # Limit to 5 prompts
