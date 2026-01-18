"""
Enhanced Search CLI
Search for fashion images using enhanced retrieval with caching and two-stage search.
"""

import os
import sys
import argparse
import time

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_engine_enhanced import EnhancedSearchEngine, visualize_results


def run_search(
    query: str,
    top_k: int = 5,
    use_cache: bool = True,
    use_two_stage: bool = True,
    color_weight: float = 0.3,
    scene_weight: float = 0.2,
    chromadb_dir: str = "./vectordb",
    index_dir: str = "./approach3_enhanced/indices"
):
    """
    Run search with enhanced retrieval.
    
    Args:
        query: Search query string
        top_k: Number of results
        use_cache: Whether to use semantic cache
        use_two_stage: Whether to use two-stage retrieval
        color_weight: Weight for color matching
        scene_weight: Weight for scene matching
        chromadb_dir: ChromaDB directory
        index_dir: Enhanced indices directory
    """
    # Initialize search engine
    engine = EnhancedSearchEngine(
        persist_directory=chromadb_dir,
        index_directory=index_dir
    )
    
    # Run search
    response = engine.search(
        query=query,
        top_k=top_k,
        use_cache=use_cache,
        use_two_stage=use_two_stage,
        color_weight=color_weight,
        scene_weight=scene_weight
    )
    
    # Display results
    visualize_results(response, max_display=top_k)
    
    return engine, response


def interactive_mode(engine: EnhancedSearchEngine):
    """Run interactive search session."""
    print("\n" + "="*60)
    print("Interactive Search Mode")
    print("="*60)
    print("Commands:")
    print("  Type a query to search")
    print("  'stats' - Show performance statistics")
    print("  'cache' - Show cache statistics")
    print("  'clear' - Clear semantic cache")
    print("  'quit' or 'exit' - Exit")
    print("="*60)
    
    while True:
        try:
            query = input("\n🔍 Search: ").strip()
            
            if not query:
                continue
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if query.lower() == 'stats':
                stats = engine.get_statistics()
                print("\n📊 Statistics:")
                print(f"  Total images: {stats['total_images']}")
                print(f"  Hierarchical scenes: {stats['hierarchical_index']['num_scenes']}")
                print(f"  Hierarchical styles: {stats['hierarchical_index']['num_styles']}")
                print(f"  Inverted index terms: {stats['inverted_index']['total_terms']}")
                print(f"  Cache size: {stats['cache']['size']}/{stats['cache']['max_size']}")
                print(f"  Cache hit rate: {stats['cache']['hit_rate']*100:.1f}%")
                continue
            
            if query.lower() == 'cache':
                cache_stats = engine.cache.get_stats()
                print("\n📦 Cache Statistics:")
                print(f"  Size: {cache_stats['size']}/{cache_stats['max_size']}")
                print(f"  Hits: {cache_stats['hits']}")
                print(f"  Misses: {cache_stats['misses']}")
                print(f"  Hit Rate: {cache_stats['hit_rate']*100:.1f}%")
                print(f"  Evictions: {cache_stats['evictions']}")
                print(f"\n  Cached Queries:")
                for q in engine.cache.get_cached_queries()[:5]:
                    print(f"    - {q}")
                continue
            
            if query.lower() == 'clear':
                engine.clear_cache()
                print("Cache cleared!")
                continue
            
            # Run search
            response = engine.search(query, top_k=5)
            visualize_results(response)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def run_benchmark(engine: EnhancedSearchEngine):
    """Run benchmark queries to demonstrate performance."""
    queries = [
        "A person in a bright yellow raincoat",
        "Professional business attire inside a modern office",
        "Someone wearing a blue shirt sitting on a park bench",
        "Casual weekend outfit for a city walk",
        "A red tie and a white shirt in a formal setting",
        "Sporty athletic wear for gym",
        "Elegant evening dress",
        "Black jacket with jeans",
    ]
    
    print("\n" + "="*60)
    print("Performance Benchmark")
    print("="*60)
    
    # First run (cold cache)
    print("\n📊 Cold Cache Run:")
    print("-" * 60)
    
    cold_times = []
    for query in queries:
        response = engine.search(query, top_k=5, use_cache=True)
        time_ms = response['performance']['total_time_ms']
        cold_times.append(time_ms)
        print(f"  {time_ms:7.2f}ms | {query[:50]}")
    
    print(f"\n  Average: {sum(cold_times)/len(cold_times):.2f}ms")
    
    # Second run (warm cache)
    print("\n📊 Warm Cache Run:")
    print("-" * 60)
    
    warm_times = []
    for query in queries:
        response = engine.search(query, top_k=5, use_cache=True)
        time_ms = response['performance']['total_time_ms']
        cache_hit = response['performance']['cache_hit']
        warm_times.append(time_ms)
        hit_str = "✓" if cache_hit else "✗"
        print(f"  {time_ms:7.2f}ms [{hit_str}] | {query[:50]}")
    
    print(f"\n  Average: {sum(warm_times)/len(warm_times):.2f}ms")
    print(f"  Speedup: {sum(cold_times)/sum(warm_times):.1f}x")
    
    # Cache stats
    cache_stats = engine.cache.get_stats()
    print(f"\n📦 Cache Stats:")
    print(f"  Hit Rate: {cache_stats['hit_rate']*100:.1f}%")
    print(f"  Hits: {cache_stats['hits']} | Misses: {cache_stats['misses']}")


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced fashion image search with caching"
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="?",
        default=None,
        help="Search query (omit for interactive mode)"
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of results"
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Run in interactive mode"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark queries"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable semantic cache"
    )
    parser.add_argument(
        "--no-two-stage",
        action="store_true",
        help="Disable two-stage retrieval"
    )
    parser.add_argument(
        "--color-weight",
        type=float,
        default=0.3,
        help="Weight for color matching (0-1)"
    )
    parser.add_argument(
        "--scene-weight",
        type=float,
        default=0.2,
        help="Weight for scene matching (0-1)"
    )
    parser.add_argument(
        "--chromadb-dir",
        type=str,
        default="./vectordb",
        help="ChromaDB directory"
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default="./approach3_enhanced/indices",
        help="Enhanced indices directory"
    )
    
    args = parser.parse_args()
    
    # Initialize engine
    print("Initializing Enhanced Search Engine...")
    engine = EnhancedSearchEngine(
        persist_directory=args.chromadb_dir,
        index_directory=args.index_dir
    )
    
    if args.benchmark:
        run_benchmark(engine)
    elif args.interactive or args.query is None:
        interactive_mode(engine)
    else:
        response = engine.search(
            query=args.query,
            top_k=args.top_k,
            use_cache=not args.no_cache,
            use_two_stage=not args.no_two_stage,
            color_weight=args.color_weight,
            scene_weight=args.scene_weight
        )
        visualize_results(response, max_display=args.top_k)
    
    # Save state on exit
    engine.save_state()


if __name__ == "__main__":
    main()
