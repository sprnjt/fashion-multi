"""
Main script for searching fashion images.
Command-line interface for the search engine.
"""

import os
import sys
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retriever.search_engine import FashionSearchEngine, visualize_results


def main():
    parser = argparse.ArgumentParser(description='Search fashion images')
    parser.add_argument(
        'query',
        type=str,
        nargs='?',
        help='Search query (or use --interactive mode)'
    )
    parser.add_argument(
        '--db-path',
        type=str,
        default='./vectordb',
        help='Path to the vector database'
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of results to return'
    )
    parser.add_argument(
        '--no-rerank',
        action='store_true',
        help='Disable re-ranking (use pure CLIP similarity)'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Interactive mode for multiple queries'
    )
    parser.add_argument(
        '--color-weight',
        type=float,
        default=0.3,
        help='Weight for color matching (0-1)'
    )
    parser.add_argument(
        '--scene-weight',
        type=float,
        default=0.2,
        help='Weight for scene matching (0-1)'
    )
    
    args = parser.parse_args()
    
    # Initialize search engine
    print("Loading search engine...")
    engine = FashionSearchEngine(
        persist_directory=args.db_path,
        collection_name="fashion_images"
    )
    
    def do_search(query: str):
        """Perform search and display results."""
        results = engine.search(
            query=query,
            top_k=args.top_k,
            use_reranking=not args.no_rerank,
            color_weight=args.color_weight,
            scene_weight=args.scene_weight
        )
        visualize_results(results, query, max_display=args.top_k)
        return results
    
    if args.interactive:
        print("\n" + "="*60)
        print("Interactive Fashion Search")
        print("Type 'quit' or 'exit' to stop")
        print("="*60)
        
        while True:
            try:
                query = input("\nEnter search query: ").strip()
                if query.lower() in ['quit', 'exit', 'q']:
                    print("Goodbye!")
                    break
                if not query:
                    continue
                do_search(query)
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    elif args.query:
        do_search(args.query)
    else:
        # Run evaluation queries
        print("\n" + "="*60)
        print("Running Evaluation Queries")
        print("="*60)
        
        eval_queries = [
            "A person in a bright yellow raincoat.",
            "Professional business attire inside a modern office.",
            "Someone wearing a blue shirt sitting on a park bench.",
            "Casual weekend outfit for a city walk.",
            "A red tie and a white shirt in a formal setting."
        ]
        
        for query in eval_queries:
            do_search(query)
            print("\n")


if __name__ == '__main__':
    main()
