#!/usr/bin/env python3
"""
Search images using Fine-tuned Fashion CLIP (ViT-L/14).

Usage:
    python search.py "red dress casual style"
    python search.py --interactive
    python search.py "crimson red blazer in modern office"
"""

import argparse
import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from search_engine import FineTunedFashionSearchEngine
from config import ModelConfig, InferenceConfig


# Sample evaluation queries matching training vocabulary
EVAL_QUERIES = [
    # Colors from training
    "crimson red tailored blazer",
    "dusty pink oversized hoodie",
    "matte black leather biker jacket",
    "emerald green silk blouse",
    "navy blue wool peacoat",
    
    # Clothing + Environment
    "professional suit in modern office",
    "casual hoodie in cozy living room",
    "leather jacket on city street during golden hour",
    "trench coat in autumn forest",
    
    # Style combinations
    "elegant formal attire",
    "relaxed casual weekend outfit",
    "sporty athleisure wear",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Search images with fine-tuned Fashion CLIP (ViT-L/14)"
    )
    
    parser.add_argument(
        "query",
        type=str,
        nargs="?",
        default=None,
        help="Search query"
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default="./best_model",
        help="Path to fine-tuned model"
    )
    parser.add_argument(
        "--vectordb-path",
        type=str,
        default="./vectordb_finetuned",
        help="Path to vector database"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results to return"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Interactive search mode"
    )
    parser.add_argument(
        "--run-eval",
        action="store_true",
        help="Run evaluation queries"
    )
    
    return parser.parse_args()


def display_results(query: str, results: list):
    """Display search results."""
    print(f"\n[QUERY] {query}")
    print("-" * 50)
    
    if not results:
        print("No results found.")
        return
    
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['filename']}")
        print(f"   Score: {result['score']:.4f} (CLIP: {result.get('clip_score', 0):.4f}, Color: {result.get('color_score', 0):.4f})")
        print(f"   Colors: {result['metadata'].get('colors', 'N/A')}")
        print(f"   Path: {result['path']}")


def interactive_search(engine: FineTunedFashionSearchEngine, top_k: int):
    """Run interactive search mode."""
    print("\n" + "=" * 60)
    print("Interactive Fashion Search (Fine-tuned CLIP)")
    print("=" * 60)
    print("Enter queries to search. Type 'quit' to exit.")
    print("Type 'eval' to run evaluation queries.")
    print("")
    print("Example queries matching training vocabulary:")
    print("   - crimson red tailored blazer")
    print("   - dusty pink oversized hoodie in cozy living room")
    print("   - matte black leather jacket on city street")
    print("=" * 60)
    
    while True:
        try:
            query = input("\n> Enter query: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if query.lower() == 'eval':
                run_evaluation(engine, top_k)
                continue
            
            results = engine.search(query, top_k=top_k)
            display_results(query, results)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break


def run_evaluation(engine: FineTunedFashionSearchEngine, top_k: int):
    """Run evaluation queries."""
    print("\n" + "=" * 60)
    print("Running Evaluation Queries")
    print("=" * 60)
    
    for query in EVAL_QUERIES:
        results = engine.search(query, top_k=top_k)
        display_results(query, results)
        print()


def main():
    args = parse_args()
    
    # Check vectordb exists
    vectordb_path = Path(args.vectordb_path)
    if not vectordb_path.exists():
        print(f"Warning: VectorDB not found at {args.vectordb_path}")
        print("Run index_images.py first to create the index.")
        print("\nExample:")
        print("  python index_images.py --image-dir ../fashion-data")
        if not args.interactive:
            sys.exit(1)
    
    # Check model path
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Warning: Fine-tuned model not found at {args.model_path}")
        model_path = None
    else:
        model_path = str(model_path)
    
    # Create configurations
    model_config = ModelConfig()
    inference_config = InferenceConfig(vectordb_path=args.vectordb_path)
    
    # Initialize search engine
    print("Loading search engine...")
    engine = FineTunedFashionSearchEngine(
        model_path=model_path,
        model_config=model_config,
        inference_config=inference_config
    )
    
    # Print stats
    stats = engine.get_index_stats()
    print(f"Indexed images: {stats['total_images']}")
    
    if stats['total_images'] == 0:
        print("\n[WARNING] No images indexed!")
        print("Run: python index_images.py --image-dir ../fashion-data")
        if not args.interactive:
            sys.exit(1)
    
    # Run appropriate mode
    if args.interactive:
        interactive_search(engine, args.top_k)
    elif args.run_eval:
        run_evaluation(engine, args.top_k)
    elif args.query:
        results = engine.search(args.query, top_k=args.top_k)
        display_results(args.query, results)
    else:
        # Default: run eval queries
        print("\nNo query provided. Running evaluation queries...")
        print("Use --interactive for interactive mode.\n")
        run_evaluation(engine, args.top_k)


if __name__ == "__main__":
    main()
