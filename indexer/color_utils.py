"""
Color extraction utilities for fashion images.
Extracts dominant colors using K-means clustering in HSV color space.
"""

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from collections import Counter
import colorsys


# Color name mappings for common fashion colors
COLOR_NAMES = {
    'red': [(0, 20), (340, 360)],
    'orange': [(20, 45)],
    'yellow': [(45, 70)],
    'green': [(70, 165)],
    'cyan': [(165, 200)],
    'blue': [(200, 260)],
    'purple': [(260, 290)],
    'pink': [(290, 340)],
    'white': 'white',
    'black': 'black',
    'gray': 'gray',
    'brown': [(10, 40)],  # Low saturation oranges/reds
}


class ColorExtractor:
    """Extract dominant colors from fashion images."""
    
    def __init__(self, n_colors: int = 5, resize_size: int = 150):
        """
        Initialize color extractor.
        
        Args:
            n_colors: Number of dominant colors to extract
            resize_size: Size to resize image for faster processing
        """
        self.n_colors = n_colors
        self.resize_size = resize_size
    
    def extract_colors(self, image: Image.Image) -> dict:
        """
        Extract dominant colors from an image.
        
        Args:
            image: PIL Image object
            
        Returns:
            dict with 'colors' (list of RGB tuples), 'color_names' (list of strings),
            'color_histogram' (normalized histogram)
        """
        # Resize for faster processing
        img = image.copy()
        img.thumbnail((self.resize_size, self.resize_size))
        
        # Convert to RGB if necessary
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # Get pixel data
        pixels = np.array(img).reshape(-1, 3)
        
        # Remove very dark and very light pixels (often background)
        brightness = np.mean(pixels, axis=1)
        mask = (brightness > 20) & (brightness < 235)
        filtered_pixels = pixels[mask]
        
        if len(filtered_pixels) < self.n_colors:
            filtered_pixels = pixels
        
        # K-means clustering
        kmeans = KMeans(n_clusters=self.n_colors, random_state=42, n_init=10)
        kmeans.fit(filtered_pixels)
        
        # Get cluster centers (dominant colors)
        colors = kmeans.cluster_centers_.astype(int)
        
        # Get color proportions
        labels = kmeans.labels_
        counts = Counter(labels)
        total = len(labels)
        
        # Sort by frequency
        sorted_colors = []
        proportions = []
        for idx, count in counts.most_common():
            sorted_colors.append(tuple(colors[idx]))
            proportions.append(count / total)
        
        # Convert to color names
        color_names = [self._rgb_to_name(c) for c in sorted_colors]
        
        # Create histogram (12 hue bins + 3 for black/white/gray)
        histogram = self._create_color_histogram(filtered_pixels)
        
        return {
            'colors': sorted_colors,
            'color_names': color_names,
            'proportions': proportions,
            'histogram': histogram.tolist()
        }
    
    def _rgb_to_hsv(self, rgb: tuple) -> tuple:
        """Convert RGB to HSV."""
        r, g, b = [x / 255.0 for x in rgb]
        h, s, v = colorsys.rgb_to_hsv(r, g, b)
        return (h * 360, s * 100, v * 100)
    
    def _rgb_to_name(self, rgb: tuple) -> str:
        """Convert RGB value to color name."""
        h, s, v = self._rgb_to_hsv(rgb)
        
        # Check for achromatic colors first
        if v < 15:
            return 'black'
        if v > 85 and s < 15:
            return 'white'
        if s < 15:
            return 'gray'
        
        # Check for brown (low saturation orange/red with medium value)
        if 10 <= h <= 40 and s < 60 and 20 < v < 70:
            return 'brown'
        
        # Map hue to color name
        for color_name, hue_ranges in COLOR_NAMES.items():
            if isinstance(hue_ranges, str):
                continue
            for hue_range in hue_ranges:
                if hue_range[0] <= h <= hue_range[1]:
                    return color_name
        
        return 'unknown'
    
    def _create_color_histogram(self, pixels: np.ndarray) -> np.ndarray:
        """Create a normalized color histogram."""
        # 12 hue bins + black + white + gray = 15 bins
        histogram = np.zeros(15)
        
        for pixel in pixels:
            h, s, v = self._rgb_to_hsv(tuple(pixel))
            
            if v < 15:
                histogram[12] += 1  # black
            elif v > 85 and s < 15:
                histogram[13] += 1  # white
            elif s < 15:
                histogram[14] += 1  # gray
            else:
                # Map hue to bin (0-11)
                bin_idx = int(h / 30) % 12
                histogram[bin_idx] += 1
        
        # Normalize
        if histogram.sum() > 0:
            histogram = histogram / histogram.sum()
        
        return histogram


def get_color_description(color_info: dict) -> str:
    """Generate a text description of the colors in an image."""
    names = color_info['color_names']
    proportions = color_info['proportions']
    
    # Get significant colors (>10% presence)
    significant = [name for name, prop in zip(names, proportions) if prop > 0.1]
    
    if not significant:
        significant = [names[0]] if names else ['unknown']
    
    return ', '.join(significant)
