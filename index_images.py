"""
Main script to index all images in the dataset.
Run this once to build the vector database.
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from indexer.index_builder import IndexBuilder


def main():
    parser = argparse.ArgumentParser(description='Index fashion images')
    parser.add_argument(
        '--image-dir', 
        type=str, 
        default='./val_test2020/test',
        help='Directory containing images to index'
    )
    parser.add_argument(
        '--db-path',
        type=str,
        default='./vectordb',
        help='Path to store the vector database'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=50,
        help='Batch size for processing'
    )
    parser.add_argument(
        '--force-reindex',
        action='store_true',
        help='Force re-indexing of all images'
    )
    
    args = parser.parse_args()
    
    # Validate image directory
    if not os.path.exists(args.image_dir):
        print(f"Error: Image directory '{args.image_dir}' not found!")
        sys.exit(1)
    
    print("="*60)
    print("Fashion Image Indexer")
    print("="*60)
    print(f"Image Directory: {args.image_dir}")
    print(f"Database Path: {args.db_path}")
    print(f"Batch Size: {args.batch_size}")
    print("="*60)
    
    # Initialize index builder
    builder = IndexBuilder(
        persist_directory=args.db_path,
        collection_name="fashion_images"
    )
    
    # Clear if force reindex
    if args.force_reindex:
        print("\nClearing existing index...")
        builder.clear_index()
    
    # Index images
    print("\nStarting indexing...")
    builder.index_images(
        image_directory=args.image_dir,
        batch_size=args.batch_size,
        skip_existing=not args.force_reindex
    )
    
    # Print stats
    print("\n" + "="*60)
    print("Index Statistics")
    print("="*60)
    stats = builder.get_collection_stats()
    print(f"Total images indexed: {stats['count']}")
    print(f"\nTop Scenes: {list(stats['scenes'].items())[:5]}")
    print(f"\nTop Styles: {list(stats['styles'].items())[:5]}")
    print(f"\nTop Colors: {list(stats['colors'].items())[:10]}")
    print("="*60)


if __name__ == '__main__':
    main()
