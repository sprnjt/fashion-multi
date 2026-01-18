"""
Enhanced VLM Search CLI with caching and two-stage retrieval.
"""

import os
import sys
import argparse

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from search_engine_vlm_enhanced import EnhancedVLMSearchEngine, visualize_results


def run_interactive(engine: EnhancedVLMSearchEngine):
    """Run interactive search mode."""
    print("\n" + "="*60)
    print("Enhanced VLM Search - Interactive Mode")
    print("="*60)
    print("Commands:")
    print("  Type a query to search")
    print("  'stats' - Show statistics")
    print("  'cache' - Show cache stats")
    print("  'clear' - Clear cache")
    print("  'keywords <colors> <clothing>' - Keyword-based search")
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
                print(f"  ChromaDB count: {stats['chromadb_count']}")
                ki = stats['keyword_index']
                print(f"  Keyword index: {ki['total_documents']} docs")
                print(f"  Colors: {ki['num_colors']} | Clothing: {ki['num_clothing']}")
                print(f"  Styles: {ki['num_styles']} | Settings: {ki['num_settings']}")
                continue
            
            if query.lower() == 'cache':
                cache_stats = engine.cache.get_stats()
                print("\n📦 Cache Statistics:")
                print(f"  Size: {cache_stats['size']}/{cache_stats['max_size']}")
                print(f"  Hits: {cache_stats['hits']} | Misses: {cache_stats['misses']}")
                print(f"  Hit Rate: {cache_stats['hit_rate']*100:.1f}%")
                print(f"  Semantic Hits: {cache_stats['semantic_hits']}")
                print(f"  Keyword Hits: {cache_stats['keyword_hits']}")
                continue
            
            if query.lower() == 'clear':
                engine.clear_cache()
                print("Cache cleared!")
                continue
            
            if query.lower().startswith('keywords '):
                # Simple keyword search
                parts = query[9:].split()
                colors = [p for p in parts if p in ['red', 'blue', 'black', 'white', 'green', 'yellow', 'pink', 'purple', 'orange', 'brown', 'gray', 'grey', 'navy', 'beige']]
                clothing = [p for p in parts if p in ['shirt', 'jacket', 'dress', 'pants', 'jeans', 'coat', 'sweater', 'blouse', 'skirt', 'suit', 'tie', 'hat']]
                
                results = engine.search_by_keywords(
                    colors=colors if colors else None,
                    clothing=clothing if clothing else None,
                    top_k=5
                )
                
                print(f"\nKeyword Search: colors={colors}, clothing={clothing}")
                for r in results:
                    print(f"  [{r['rank']}] {r['filename']}")
                    print(f"      Colors: {r['colors']} | Clothing: {r['clothing']}")
                continue
            
            # Regular search
            response = engine.search(query, top_k=5)
            visualize_results(response)
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


def run_benchmark(engine: EnhancedVLMSearchEngine):
    """Run benchmark queries."""
    queries = [
        "red dress in outdoor setting",
        "man wearing black suit in office",
        "casual blue jeans and white shirt",
        "elegant evening gown",
        "sporty athletic outfit",
        "woman in yellow sundress on beach",
        "formal business attire",
        "cozy sweater for winter",
    ]
    
    print("\n" + "="*60)
    print("Performance Benchmark")
    print("="*60)
    
    # Cold run
    print("\n📊 Cold Cache Run:")
    print("-"*60)
    
    cold_times = []
    for query in queries:
        response = engine.search(query, top_k=5)
        time_ms = response['performance']['total_time_ms']
        cold_times.append(time_ms)
        print(f"  {time_ms:7.2f}ms | {query[:45]}")
    
    print(f"\n  Average: {sum(cold_times)/len(cold_times):.2f}ms")
    
    # Warm run
    print("\n📊 Warm Cache Run:")
    print("-"*60)
    
    warm_times = []
    for query in queries:
        response = engine.search(query, top_k=5)
        time_ms = response['performance']['total_time_ms']
        cache_hit = response['performance']['cache_hit']
        warm_times.append(time_ms)
        hit_str = "✓" if cache_hit else "✗"
        print(f"  {time_ms:7.2f}ms [{hit_str}] | {query[:45]}")
    
    print(f"\n  Average: {sum(warm_times)/len(warm_times):.2f}ms")
    print(f"  Speedup: {sum(cold_times)/sum(warm_times):.1f}x")
    
    # Cache stats
    cache_stats = engine.cache.get_stats()
    print(f"\n📦 Cache Stats:")
    print(f"  Hit Rate: {cache_stats['hit_rate']*100:.1f}%")


def main():
    parser = argparse.ArgumentParser(
        description="Enhanced VLM search with caching"
    )
    parser.add_argument(
        "query",
        type=str,
        nargs="?",
        default=None,
        help="Search query"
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
        help="Interactive mode"
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run benchmark"
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable cache"
    )
    parser.add_argument(
        "--no-two-stage",
        action="store_true",
        help="Disable two-stage retrieval"
    )
    parser.add_argument(
        "--chromadb-dir",
        type=str,
        default="./approach4_vlm/vectordb-vlm",
        help="ChromaDB directory"
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default="./enhanced_approach4/indices",
        help="Enhanced indices directory"
    )
    
    args = parser.parse_args()
    
    # Initialize engine
    print("Initializing Enhanced VLM Search Engine...")
    engine = EnhancedVLMSearchEngine(
        chromadb_dir=args.chromadb_dir,
        index_dir=args.index_dir
    )
    
    if args.benchmark:
        run_benchmark(engine)
    elif args.interactive or args.query is None:
        run_interactive(engine)
    else:
        response = engine.search(
            query=args.query,
            top_k=args.top_k,
            use_cache=not args.no_cache,
            use_two_stage=not args.no_two_stage
        )
        visualize_results(response, max_display=args.top_k)
    
    # Save state
    engine.save_state()


if __name__ == "__main__":
    main()
