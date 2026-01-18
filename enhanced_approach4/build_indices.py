"""
Build enhanced indices for VLM-based retrieval.
Processes captions and builds keyword index.
"""

import os
import sys
import json
import argparse
import time
from tqdm import tqdm
import numpy as np

# Add parent directory
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import chromadb
from chromadb.config import Settings

from caption_processor import CaptionProcessor
from keyword_index import KeywordIndex
from hierarchical_vlm import VLMHierarchicalIndex


def build_vlm_indices(
    chromadb_dir: str = "./approach4_vlm/vectordb-vlm",
    output_dir: str = "./enhanced_approach4/indices",
    collection_name: str = "fashion_captions",
    rebuild: bool = False
):
    """
    Build enhanced indices from VLM ChromaDB data.
    
    Args:
        chromadb_dir: ChromaDB directory with VLM captions
        output_dir: Output directory for indices
        collection_name: ChromaDB collection name
        rebuild: Rebuild even if indices exist
    """
    print("="*60)
    print("Enhanced VLM Index Builder")
    print("="*60)
    
    os.makedirs(output_dir, exist_ok=True)
    
    keyword_path = os.path.join(output_dir, "keyword_index.json")
    hier_path = os.path.join(output_dir, "hierarchical_index.json")
    embeddings_path = os.path.join(output_dir, "embeddings.npz")
    metadata_path = os.path.join(output_dir, "metadata.json")
    
    if not rebuild and os.path.exists(keyword_path):
        print("\nIndices already exist. Use --rebuild to recreate.")
        keyword_index = KeywordIndex()
        keyword_index.load(keyword_path)
        print(f"Keyword Index: {len(keyword_index)} documents")
        print(f"\nStatistics:")
        stats = keyword_index.get_statistics()
        print(f"  Colors: {stats['num_colors']}")
        print(f"  Clothing: {stats['num_clothing']}")
        print(f"  Styles: {stats['num_styles']}")
        print(f"  Settings: {stats['num_settings']}")
        return
    
    # Connect to ChromaDB
    print("\n1. Connecting to ChromaDB...")
    try:
        client = chromadb.PersistentClient(
            path=chromadb_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        collection = client.get_collection(name=collection_name)
        total = collection.count()
        print(f"   Found {total} documents")
    except Exception as e:
        print(f"   Error: Could not connect to ChromaDB: {e}")
        print(f"   Make sure you've indexed images with approach4_vlm first.")
        return
    
    if total == 0:
        print("   No documents in collection. Run approach4_vlm indexing first.")
        return
    
    # Initialize
    print("\n2. Initializing processors...")
    caption_processor = CaptionProcessor()
    keyword_index = KeywordIndex()
    hier_index = VLMHierarchicalIndex()
    all_embeddings = {}
    all_metadata = {}
    
    # Process documents
    print("\n3. Processing captions and building indices...")
    start_time = time.time()
    
    batch_size = 100
    offset = 0
    
    pbar = tqdm(total=total, desc="Processing")
    
    entity_stats = {
        'colors': 0,
        'clothing': 0,
        'styles': 0,
        'settings': 0
    }
    
    while offset < total:
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=['embeddings', 'metadatas', 'documents']
        )
        
        for idx, doc_id in enumerate(results['ids']):
            metadata = results['metadatas'][idx]
            embedding = results['embeddings'][idx] if results['embeddings'] is not None else None
            caption = results['documents'][idx] if results['documents'] else ''
            
            # Store embedding
            if embedding is not None:
                all_embeddings[doc_id] = np.array(embedding)
            
            # Store metadata
            all_metadata[doc_id] = {
                **metadata,
                'caption': caption
            }
            
            # Process caption
            if caption:
                entities = caption_processor.process(caption)
                
                # Update stats
                entity_stats['colors'] += len(entities.colors)
                entity_stats['clothing'] += len(entities.clothing)
                entity_stats['styles'] += len(entities.styles)
                entity_stats['settings'] += len(entities.settings)
                
                # Add to keyword index
                keyword_index.add(
                    doc_id=doc_id,
                    colors=entities.colors,
                    clothing=entities.clothing,
                    styles=entities.styles,
                    settings=entities.settings,
                    keywords=entities.keywords,
                    caption=caption
                )
                
                # Add to hierarchical index
                hier_index.add(
                    doc_id=doc_id,
                    setting=entities.settings[0] if entities.settings else 'unknown',
                    style=entities.styles[0] if entities.styles else 'unknown',
                    colors=entities.colors
                )
            
            pbar.update(1)
        
        offset += batch_size
    
    pbar.close()
    print(f"   Processing took {time.time() - start_time:.2f}s")
    
    # Save indices
    print("\n4. Saving indices...")
    start_time = time.time()
    
    keyword_index.save(keyword_path)
    print(f"   Saved keyword index: {keyword_path}")
    
    hier_index.save(hier_path)
    print(f"   Saved hierarchical index: {hier_path}")
    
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
    
    stats = keyword_index.get_statistics()
    
    print(f"\nTotal Documents: {stats['total_documents']}")
    print(f"Total Entities Extracted: {sum(entity_stats.values())}")
    
    print(f"\nEntity Types:")
    print(f"  Unique Colors: {stats['num_colors']}")
    print(f"  Unique Clothing: {stats['num_clothing']}")
    print(f"  Unique Styles: {stats['num_styles']}")
    print(f"  Unique Settings: {stats['num_settings']}")
    
    print(f"\nTop Colors:")
    for color, count in list(stats['top_colors'].items())[:5]:
        print(f"  {color}: {count}")
    
    print(f"\nTop Clothing:")
    for item, count in list(stats['top_clothing'].items())[:5]:
        print(f"  {item}: {count}")
    
    # Hierarchical index statistics
    hier_stats = hier_index.get_statistics()
    print(f"\nHierarchical Index:")
    print(f"  Settings: {hier_stats['num_settings']}")
    print(f"  Styles: {hier_stats['num_styles']}")
    print(f"  Colors: {hier_stats['num_colors']}")
    
    print(f"\nTop Settings:")
    for setting, count in list(hier_stats.get('top_settings', {}).items())[:5]:
        print(f"  {setting}: {count}")
    
    print("\n" + "="*60)
    print("Index building complete!")
    print("="*60)


def main():
    parser = argparse.ArgumentParser(
        description="Build enhanced indices for VLM retrieval"
    )
    parser.add_argument(
        "--chromadb-dir",
        type=str,
        default="./approach4_vlm/vectordb-vlm",
        help="ChromaDB directory with VLM data"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./enhanced_approach4/indices",
        help="Output directory for indices"
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="fashion_captions",
        help="ChromaDB collection name"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild indices even if they exist"
    )
    
    args = parser.parse_args()
    
    build_vlm_indices(
        chromadb_dir=args.chromadb_dir,
        output_dir=args.output_dir,
        collection_name=args.collection,
        rebuild=args.rebuild
    )


if __name__ == "__main__":
    main()
