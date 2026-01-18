"""
Enhanced Index Builder CLI
Builds enhanced indices (hierarchical + inverted) for fashion image retrieval.
"""

import os
import sys
import json
import argparse
import time
from tqdm import tqdm
from PIL import Image
import numpy as np

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from hierarchical_index import HierarchicalIndex
from inverted_index import InvertedIndex

from indexer.feature_extractor import FeatureExtractor
from indexer.color_utils import ColorExtractor, get_color_description
from indexer.index_builder import IndexBuilder


def build_enhanced_indices(
    image_directory: str,
    output_directory: str = "./approach3_enhanced/indices",
    chromadb_directory: str = "./vectordb",
    batch_size: int = 50,
    rebuild: bool = False
):
    """
    Build enhanced indices for fashion image retrieval.
    
    Args:
        image_directory: Directory containing fashion images
        output_directory: Directory to save enhanced indices
        chromadb_directory: Directory for ChromaDB storage
        batch_size: Batch size for processing
        rebuild: If True, rebuild from scratch even if indices exist
    """
    print("="*60)
    print("Enhanced Index Builder")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_directory, exist_ok=True)
    
    # Check if indices already exist
    hier_path = os.path.join(output_directory, "hierarchical_index.json")
    inv_path = os.path.join(output_directory, "inverted_index.json")
    embeddings_path = os.path.join(output_directory, "embeddings.npz")
    metadata_path = os.path.join(output_directory, "metadata.json")
    
    if not rebuild and all(os.path.exists(p) for p in [hier_path, inv_path]):
        print("\nEnhanced indices already exist. Use --rebuild to recreate.")
        print("Loading existing indices...")
        
        hier_index = HierarchicalIndex()
        hier_index.load(hier_path)
        
        inv_index = InvertedIndex()
        inv_index.load(inv_path)
        
        print(f"Hierarchical Index: {len(hier_index)} images")
        print(f"Inverted Index: {len(inv_index)} images")
        return
    
    # Initialize components
    print("\n1. Initializing components...")
    start_time = time.time()
    
    feature_extractor = FeatureExtractor()
    color_extractor = ColorExtractor()
    
    hier_index = HierarchicalIndex()
    inv_index = InvertedIndex()
    
    all_embeddings = {}
    all_metadata = {}
    
    print(f"   Initialization took {time.time() - start_time:.2f}s")
    
    # Build ChromaDB index first (if not exists)
    print("\n2. Building/Loading ChromaDB index...")
    index_builder = IndexBuilder(
        persist_directory=chromadb_directory,
        collection_name="fashion_images"
    )
    
    existing_count = index_builder.collection.count()
    if existing_count == 0:
        print(f"   Indexing images from {image_directory}...")
        index_builder.index_images(image_directory, batch_size=batch_size)
    else:
        print(f"   ChromaDB already has {existing_count} images")
    
    # Build enhanced indices from ChromaDB
    print("\n3. Building enhanced indices...")
    start_time = time.time()
    
    # Get all data from ChromaDB
    total = index_builder.collection.count()
    batch_size_fetch = 500
    offset = 0
    
    pbar = tqdm(total=total, desc="Building indices")
    
    while offset < total:
        results = index_builder.collection.get(
            limit=batch_size_fetch,
            offset=offset,
            include=['embeddings', 'metadatas']
        )
        
        for idx, img_id in enumerate(results['ids']):
            metadata = results['metadatas'][idx]
            embedding = results['embeddings'][idx] if results['embeddings'] is not None else None
            
            # Store embedding
            if embedding is not None:
                all_embeddings[img_id] = np.array(embedding)
            
            # Store metadata
            all_metadata[img_id] = metadata
            
            # Extract attributes
            scene = metadata.get('scene', 'unknown')
            style = metadata.get('style', 'unknown')
            colors_str = metadata.get('colors', '')
            colors = [c.strip() for c in colors_str.split(',') if c.strip()]
            
            # Add to hierarchical index
            hier_index.add_image(
                image_id=img_id,
                scene=scene,
                style=style,
                colors=colors
            )
            
            # Add to inverted index
            inv_index.add(
                doc_id=img_id,
                colors=colors,
                styles=[style] if style else None,
                scenes=[scene] if scene else None
            )
            
            pbar.update(1)
        
        offset += batch_size_fetch
    
    pbar.close()
    print(f"   Enhanced indices built in {time.time() - start_time:.2f}s")
    
    # Save indices
    print("\n4. Saving indices to disk...")
    start_time = time.time()
    
    hier_index.save(hier_path)
    print(f"   Saved hierarchical index: {hier_path}")
    
    inv_index.save(inv_path)
    print(f"   Saved inverted index: {inv_path}")
    
    np.savez_compressed(embeddings_path, **all_embeddings)
    print(f"   Saved embeddings: {embeddings_path}")
    
    with open(metadata_path, 'w') as f:
        json.dump(all_metadata, f)
    print(f"   Saved metadata: {metadata_path}")
    
    print(f"   Saving took {time.time() - start_time:.2f}s")
    
    # Print statistics
    print("\n" + "="*60)
    print("Index Statistics")
    print("="*60)
    
    hier_stats = hier_index.get_statistics()
    inv_stats = inv_index.get_statistics()
    
    print(f"\nTotal Images: {len(all_embeddings)}")
    
    print(f"\nHierarchical Index:")
    print(f"  Scenes: {hier_stats['num_scenes']}")
    print(f"  Styles: {hier_stats['num_styles']}")
    print(f"  Colors: {hier_stats['num_colors']}")
    
    print(f"\nScene Distribution:")
    for scene, count in list(hier_stats['scene_distribution'].items())[:5]:
        print(f"  {scene}: {count}")
    
    print(f"\nInverted Index:")
    print(f"  Color terms: {inv_stats['num_color_terms']}")
    print(f"  Style terms: {inv_stats['num_style_terms']}")
    print(f"  Scene terms: {inv_stats['num_scene_terms']}")
    
    print(f"\nTop Colors:")
    for color, count in list(inv_stats['top_colors'].items())[:5]:
        print(f"  {color}: {count}")
    
    print("\n" + "="*60)
    print("Enhanced indexing complete!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Build enhanced indices for fashion image retrieval"
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="./fashion-data",
        help="Directory containing fashion images"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./approach3_enhanced/indices",
        help="Directory to save enhanced indices"
    )
    parser.add_argument(
        "--chromadb-dir",
        type=str,
        default="./vectordb",
        help="Directory for ChromaDB storage"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Batch size for processing"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild indices even if they exist"
    )
    
    args = parser.parse_args()
    
    build_enhanced_indices(
        image_directory=args.image_dir,
        output_directory=args.output_dir,
        chromadb_directory=args.chromadb_dir,
        batch_size=args.batch_size,
        rebuild=args.rebuild
    )


if __name__ == "__main__":
    main()
