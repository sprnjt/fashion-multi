"""
Main indexing script for VLM-based fashion retrieval.
Uses InternVL3-1B to generate captions for all images.
"""

import argparse
import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from approach4_vlm.index_builder import VLMIndexBuilder


def main():
    parser = argparse.ArgumentParser(
        description="Index fashion images using VLM captions (Approach 4)"
    )
    parser.add_argument(
        "--image-dir",
        type=str,
        default="../fashion-data",
        help="Directory containing images to index"
    )
    parser.add_argument(
        "--db-dir",
        type=str,
        default="./vectordb-vlm",
        help="Directory to store the vector database"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=10,
        help="Number of images to process per batch"
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Maximum number of images to index (for testing)"
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Clear existing index and rebuild"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="indexing_checkpoint.json",
        help="Checkpoint file for resume capability"
    )
    
    args = parser.parse_args()
    
    # Resolve paths
    script_dir = os.path.dirname(os.path.abspath(__file__))
    image_dir = os.path.join(script_dir, args.image_dir) if not os.path.isabs(args.image_dir) else args.image_dir
    db_dir = os.path.join(script_dir, args.db_dir) if not os.path.isabs(args.db_dir) else args.db_dir
    checkpoint_file = os.path.join(script_dir, args.checkpoint)
    
    print("="*60)
    print("VLM Fashion Image Indexer (Approach 4)")
    print("="*60)
    print(f"Image directory: {image_dir}")
    print(f"Database directory: {db_dir}")
    print(f"Batch size: {args.batch_size}")
    if args.max_images:
        print(f"Max images: {args.max_images}")
    print("="*60)
    
    # Check image directory exists
    if not os.path.exists(image_dir):
        print(f"Error: Image directory not found: {image_dir}")
        sys.exit(1)
    
    # Initialize index builder
    index_builder = VLMIndexBuilder(
        persist_directory=db_dir,
        collection_name="fashion_captions"
    )
    
    # Clear if force reindex
    if args.force_reindex:
        print("Clearing existing index...")
        index_builder.clear_index()
        if os.path.exists(checkpoint_file):
            os.remove(checkpoint_file)
    
    # Run indexing
    index_builder.index_images(
        image_directory=image_dir,
        batch_size=args.batch_size,
        skip_existing=True,
        max_images=args.max_images,
        checkpoint_file=checkpoint_file
    )
    
    # Print stats
    print("\n" + "="*60)
    print("Indexing Statistics")
    print("="*60)
    stats = index_builder.get_collection_stats()
    print(f"Total indexed images: {stats['count']}")
    if 'sample_captions' in stats:
        print("\nSample captions:")
        for i, caption in enumerate(stats['sample_captions'], 1):
            preview = caption[:150] + "..." if len(caption) > 150 else caption
            print(f"  {i}. {preview}")
    print("="*60)


if __name__ == "__main__":
    main()
