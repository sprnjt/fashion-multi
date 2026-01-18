"""
Color extraction utilities for Fashion CLIP fine-tuning.

Extracts dominant colors from images to assist with:
1. Generating accurate color-based captions
2. Creating hard negatives for compositional learning
3. Hybrid search color matching
"""

import cv2
import numpy as np
from PIL import Image
from typing import Dict, List, Optional, Tuple
from collections import Counter
from sklearn.cluster import KMeans


# Standard fashion color definitions with RGB values
COLOR_DEFINITIONS = {
    "red": (255, 0, 0),
    "dark_red": (139, 0, 0),
    "crimson": (220, 20, 60),
    "blue": (0, 0, 255),
    "navy": (0, 0, 128),
    "sky_blue": (135, 206, 235),
    "royal_blue": (65, 105, 225),
    "green": (0, 128, 0),
    "olive": (128, 128, 0),
    "teal": (0, 128, 128),
    "emerald": (80, 200, 120),
    "yellow": (255, 255, 0),
    "gold": (255, 215, 0),
    "orange": (255, 165, 0),
    "coral": (255, 127, 80),
    "purple": (128, 0, 128),
    "violet": (238, 130, 238),
    "lavender": (230, 230, 250),
    "magenta": (255, 0, 255),
    "pink": (255, 192, 203),
    "hot_pink": (255, 105, 180),
    "brown": (139, 69, 19),
    "tan": (210, 180, 140),
    "beige": (245, 245, 220),
    "cream": (255, 253, 208),
    "white": (255, 255, 255),
    "ivory": (255, 255, 240),
    "black": (0, 0, 0),
    "charcoal": (54, 69, 79),
    "gray": (128, 128, 128),
    "silver": (192, 192, 192),
    "light_gray": (211, 211, 211),
    "khaki": (195, 176, 145),
    "burgundy": (128, 0, 32),
    "maroon": (128, 0, 0),
    "turquoise": (64, 224, 208),
    "mint": (189, 252, 201),
    "peach": (255, 218, 185),
}

# Simplified color names for captions
SIMPLE_COLOR_MAP = {
    "dark_red": "red",
    "crimson": "red",
    "royal_blue": "blue",
    "sky_blue": "light blue",
    "emerald": "green",
    "olive": "olive green",
    "gold": "gold",
    "coral": "coral",
    "violet": "purple",
    "lavender": "lavender",
    "magenta": "pink",
    "hot_pink": "pink",
    "tan": "beige",
    "cream": "cream",
    "ivory": "white",
    "charcoal": "dark gray",
    "light_gray": "light gray",
    "silver": "gray",
    "maroon": "maroon",
    "peach": "peach",
}


def rgb_to_hsv(r: int, g: int, b: int) -> Tuple[float, float, float]:
    """Convert RGB to HSV color space."""
    r, g, b = r / 255.0, g / 255.0, b / 255.0
    max_c = max(r, g, b)
    min_c = min(r, g, b)
    diff = max_c - min_c
    
    if max_c == min_c:
        h = 0
    elif max_c == r:
        h = (60 * ((g - b) / diff) + 360) % 360
    elif max_c == g:
        h = (60 * ((b - r) / diff) + 120) % 360
    else:
        h = (60 * ((r - g) / diff) + 240) % 360
    
    s = 0 if max_c == 0 else (diff / max_c)
    v = max_c
    
    return h, s, v


def color_distance(c1: Tuple[int, int, int], c2: Tuple[int, int, int]) -> float:
    """
    Calculate perceptual color distance using weighted Euclidean distance.
    
    Uses weights that approximate human perception.
    """
    r1, g1, b1 = c1
    r2, g2, b2 = c2
    
    # Weighted distance based on human perception
    r_mean = (r1 + r2) / 2
    delta_r = r1 - r2
    delta_g = g1 - g2
    delta_b = b1 - b2
    
    # Redmean formula for better perceptual distance
    distance = np.sqrt(
        (2 + r_mean / 256) * delta_r ** 2 +
        4 * delta_g ** 2 +
        (2 + (255 - r_mean) / 256) * delta_b ** 2
    )
    
    return distance


def get_color_name(rgb: Tuple[int, int, int]) -> str:
    """
    Map an RGB color to the closest named color.
    
    Args:
        rgb: RGB tuple (r, g, b)
    
    Returns:
        Color name string
    """
    min_distance = float('inf')
    closest_color = "unknown"
    
    for color_name, color_rgb in COLOR_DEFINITIONS.items():
        distance = color_distance(rgb, color_rgb)
        if distance < min_distance:
            min_distance = distance
            closest_color = color_name
    
    # Simplify color name for captions
    return SIMPLE_COLOR_MAP.get(closest_color, closest_color)


def extract_dominant_colors(
    image: Image.Image,
    n_colors: int = 5,
    remove_background: bool = True,
    min_saturation: float = 0.1,
    min_value: float = 0.15,
    max_value: float = 0.95
) -> List[Dict]:
    """
    Extract dominant colors from an image using K-means clustering.
    
    Args:
        image: PIL Image
        n_colors: Number of colors to extract
        remove_background: Whether to filter out likely background colors
        min_saturation: Minimum saturation threshold
        min_value: Minimum brightness threshold
        max_value: Maximum brightness threshold (to filter white)
    
    Returns:
        List of color dictionaries with 'rgb', 'name', 'percentage'
    """
    # Convert to RGB and resize for efficiency
    image = image.convert("RGB")
    image = image.resize((150, 150))
    
    # Convert to numpy array
    pixels = np.array(image).reshape(-1, 3)
    
    if remove_background:
        # Filter pixels based on saturation and value
        pixels_filtered = []
        for pixel in pixels:
            r, g, b = pixel
            h, s, v = rgb_to_hsv(r, g, b)
            
            # Keep pixels with reasonable saturation and brightness
            if s >= min_saturation and min_value <= v <= max_value:
                pixels_filtered.append(pixel)
        
        if len(pixels_filtered) > n_colors * 10:
            pixels = np.array(pixels_filtered)
    
    if len(pixels) < n_colors:
        pixels = np.array(image).reshape(-1, 3)
    
    # Apply K-means clustering
    try:
        kmeans = KMeans(n_clusters=n_colors, random_state=42, n_init=10)
        kmeans.fit(pixels)
        
        # Get cluster centers and labels
        colors = kmeans.cluster_centers_.astype(int)
        labels = kmeans.labels_
        
        # Count pixels per cluster
        label_counts = Counter(labels)
        total_pixels = len(labels)
        
        # Create color list sorted by frequency
        color_list = []
        for i, (color_idx, count) in enumerate(label_counts.most_common()):
            rgb = tuple(colors[color_idx])
            percentage = count / total_pixels
            
            color_list.append({
                "rgb": rgb,
                "name": get_color_name(rgb),
                "percentage": round(percentage * 100, 1),
                "hex": "#{:02x}{:02x}{:02x}".format(*rgb)
            })
        
        return color_list
        
    except Exception as e:
        print(f"Error in color extraction: {e}")
        return []


def create_color_histogram(
    image: Image.Image,
    n_bins: int = 15
) -> np.ndarray:
    """
    Create a color histogram for an image in HSV space.
    
    This is useful for color-based image similarity.
    """
    # Convert to HSV
    image = image.convert("RGB")
    image_np = np.array(image)
    image_hsv = cv2.cvtColor(image_np, cv2.COLOR_RGB2HSV)
    
    # Create histogram
    hist = cv2.calcHist(
        [image_hsv], 
        [0, 1], 
        None, 
        [n_bins, n_bins],
        [0, 180, 0, 256]
    )
    
    # Normalize
    hist = cv2.normalize(hist, hist).flatten()
    
    return hist


def compare_color_histograms(
    hist1: np.ndarray,
    hist2: np.ndarray,
    method: str = "correlation"
) -> float:
    """
    Compare two color histograms.
    
    Args:
        hist1, hist2: Color histograms
        method: Comparison method ('correlation', 'chi-squared', 'intersection', 'bhattacharyya')
    
    Returns:
        Similarity score (0-1, higher is more similar)
    """
    methods = {
        "correlation": cv2.HISTCMP_CORREL,
        "chi-squared": cv2.HISTCMP_CHISQR,
        "intersection": cv2.HISTCMP_INTERSECT,
        "bhattacharyya": cv2.HISTCMP_BHATTACHARYYA
    }
    
    cv_method = methods.get(method, cv2.HISTCMP_CORREL)
    similarity = cv2.compareHist(hist1, hist2, cv_method)
    
    # Normalize to 0-1 range
    if method == "correlation":
        similarity = (similarity + 1) / 2
    elif method == "chi-squared":
        similarity = 1 / (1 + similarity)
    elif method == "bhattacharyya":
        similarity = 1 - similarity
    
    return similarity


def get_color_caption(
    image: Image.Image,
    max_colors: int = 2
) -> str:
    """
    Generate a color description for an image.
    
    Args:
        image: PIL Image
        max_colors: Maximum number of colors to include
    
    Returns:
        Color description string (e.g., "red and blue")
    """
    colors = extract_dominant_colors(image, n_colors=max_colors + 2)
    
    if not colors:
        return ""
    
    # Get unique color names
    color_names = []
    seen = set()
    
    for color in colors[:max_colors + 1]:
        name = color["name"]
        if name not in seen and color["percentage"] > 5:
            color_names.append(name)
            seen.add(name)
        
        if len(color_names) >= max_colors:
            break
    
    if not color_names:
        return ""
    elif len(color_names) == 1:
        return color_names[0]
    elif len(color_names) == 2:
        return f"{color_names[0]} and {color_names[1]}"
    else:
        return ", ".join(color_names[:-1]) + f", and {color_names[-1]}"


def create_color_embedding(
    image: Image.Image,
    n_colors: int = 5
) -> np.ndarray:
    """
    Create a fixed-size color embedding for an image.
    
    This can be used as an additional feature for retrieval.
    """
    colors = extract_dominant_colors(image, n_colors=n_colors)
    
    # Create embedding: [r, g, b, percentage] for each color
    embedding = np.zeros(n_colors * 4)
    
    for i, color in enumerate(colors):
        if i >= n_colors:
            break
        
        r, g, b = color["rgb"]
        pct = color["percentage"] / 100
        
        embedding[i * 4:(i + 1) * 4] = [r / 255, g / 255, b / 255, pct]
    
    return embedding
