#!/usr/bin/env python3
"""
Index images using Fine-tuned Fashion CLIP (ViT-L/14).

Usage:
    python index_images.py --image-dir ../fashion-data
    python index_images.py --image-dir ../fashion-data --force-reindex
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from search_engine import FineTunedFashionSearchEngine
from config import ModelConfig, InferenceConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Index images with fine-tuned Fashion CLIP (ViT-L/14)"
    )
    
    parser.add_argument(
        "--image-dir",
        type=str,
        default="../fashion-data",
        help="Path to image directory"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./best_model",
        help="Path to fine-tuned model (default: ./best_model)"
    )
    parser.add_argument(
        "--vectordb-path",
        type=str,
        default="./vectordb_finetuned",
        help="Path for vector database"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Batch size for encoding"
    )
    parser.add_argument(
        "--force-reindex",
        action="store_true",
        help="Clear and rebuild entire index"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Check image directory
    image_dir = Path(args.image_dir)
    if not image_dir.exists():
        print(f"Error: Image directory not found: {args.image_dir}")
        print("Make sure you have the fashion-data folder in the parent directory")
        sys.exit(1)
    
    # Check model path
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Warning: Fine-tuned model not found at {args.model_path}")
        print("Will use base CLIP model instead (not recommended)")
        model_path = None
    else:
        model_path = str(model_path)
    
    print("=" * 60)
    print("Indexing Images with Fine-tuned Fashion CLIP (ViT-L/14)")
    print("=" * 60)
    print(f"Image directory: {args.image_dir}")
    print(f"Model: {model_path or 'base model'}")
    print(f"VectorDB: {args.vectordb_path}")
    print(f"Batch size: {args.batch_size}")
    print("=" * 60)
    
    # Create configurations
    model_config = ModelConfig()
    inference_config = InferenceConfig(vectordb_path=args.vectordb_path)
    
    # Initialize search engine
    engine = FineTunedFashionSearchEngine(
        model_path=model_path,
        model_config=model_config,
        inference_config=inference_config
    )
    
    # Index images
    engine.index_images(
        image_dir=args.image_dir,
        batch_size=args.batch_size,
        force_reindex=args.force_reindex
    )
    
    # Print stats
    stats = engine.get_index_stats()
    print("\n" + "=" * 60)
    print("[OK] Indexing Complete!")
    print("=" * 60)
    print(f"Total images indexed: {stats['total_images']}")
    print(f"Embedding dimension: {stats['embedding_dim']}")
    print(f"VectorDB: {stats['vectordb_path']}")
    print("=" * 60)
    print("\nNext: Run search.py to search!")


if __name__ == "__main__":
    main()
