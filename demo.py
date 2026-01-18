"""
Gradio-based demo interface for the Fashion Search Engine.
Provides access to all 5 retrieval approaches via tabs.
"""

import os
import sys
import gradio as gr
from PIL import Image
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import search engines (lazy loading implemented in handlers)
from retriever.search_engine import FashionSearchEngine
from approach4_vlm.search_engine import VLMSearchEngine
from approach3_enhanced.search_engine_enhanced import EnhancedSearchEngine
from enhanced_approach4.search_engine_vlm_enhanced import EnhancedVLMSearchEngine

# Try to import Approach 2
try:
    from approach2_finetune_clip.search_engine import FineTunedFashionSearchEngine
    APPROACH2_AVAILABLE = True
except ImportError:
    APPROACH2_AVAILABLE = False
    print("Warning: Approach 2 (Fine-tuned CLIP) not available")


# Global search engine instances
engines = {
    "A2": None,
    "A3": None,
    "A4": None,
    "A3_Enhanced": None,
    "A4_Enhanced": None
}

# Fixed number of results
NUM_RESULTS = 3

def get_engine(name):
    """Lazy load search engines."""
    global engines
    
    if engines[name] is None:
        print(f"Initializing {name} engine...")
        
        if name == "A2" and APPROACH2_AVAILABLE:
            engines["A2"] = FineTunedFashionSearchEngine(
                model_path="./approach2_finetune_clip/best_model",
                inference_config=None
            )
            
        elif name == "A3":
            engines["A3"] = FashionSearchEngine(
                persist_directory="./vectordb",
                collection_name="fashion_images"
            )
            
        elif name == "A4":
            engines["A4"] = VLMSearchEngine(
                persist_directory="./approach4_vlm/vectordb-vlm",
                collection_name="fashion_captions"
            )
            
        elif name == "A3_Enhanced":
            engines["A3_Enhanced"] = EnhancedSearchEngine(
                persist_directory="./vectordb",
                index_directory="./approach3_enhanced/indices"
            )
            
        elif name == "A4_Enhanced":
            engines["A4_Enhanced"] = EnhancedVLMSearchEngine(
                chromadb_dir="./approach4_vlm/vectordb-vlm",
                index_dir="./enhanced_approach4/indices"
            )
            
    return engines[name]


def search_a2(query):
    """Handler for Approach 2 (Fine-tuned CLIP)."""
    if not query.strip():
        return [], "Please enter a query."
    
    if not APPROACH2_AVAILABLE:
        return [], "Approach 2 not available. Check if best_model folder exists."
        
    try:
        eng = get_engine("A2")
        if eng is None:
            return [], "Failed to initialize Approach 2 engine."
            
        results = eng.search(query=query, top_k=NUM_RESULTS)
        
        gallery = []
        details = f"**Query:** {query}\n"
        details += f"**Model:** Fine-tuned CLIP ViT-L/14\n\n"
        
        for i, r in enumerate(results, 1):
            if os.path.exists(r['path']):
                img = Image.open(r['path'])
                gallery.append((img, f"Score: {r['score']:.3f}"))
                
                details += f"**{i}. {r['filename']}**\n"
                details += f"- Score: {r['score']:.4f}\n"
                details += f"- CLIP Score: {r.get('clip_score', 0):.4f}\n"
                details += f"- Colors: {r['metadata'].get('colors', 'N/A')}\n\n"
                
        return gallery, details
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def search_a3(query, color_weight, scene_weight):
    """Handler for Approach 3 (Base)."""
    if not query.strip():
        return [], "Please enter a query."
        
    try:
        eng = get_engine("A3")
        results = eng.search(
            query=query,
            top_k=NUM_RESULTS,
            use_reranking=True,
            color_weight=color_weight,
            scene_weight=scene_weight
        )
        
        gallery = []
        details = f"**Query:** {query}\n\n"
        
        for i, r in enumerate(results, 1):
            if os.path.exists(r['path']):
                img = Image.open(r['path'])
                gallery.append((img, f"Score: {r['score']:.3f}"))
                
                details += f"**{i}. {r['filename']}**\n"
                details += f"- Score: {r['score']:.4f}\n"
                details += f"- Scene: {r['scene']}\n"
                details += f"- Colors: {r['colors']}\n\n"
                
        return gallery, details
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def search_a4(query):
    """Handler for Approach 4 (VLM Base)."""
    if not query.strip():
        return [], "Please enter a query."
        
    try:
        eng = get_engine("A4")
        results = eng.search(query=query, top_k=NUM_RESULTS)
        
        gallery = []
        details = f"**Query:** {query}\n\n"
        
        for i, r in enumerate(results, 1):
            if os.path.exists(r['path']):
                img = Image.open(r['path'])
                gallery.append((img, f"Sim: {r['similarity']:.3f}"))
                
                details += f"**{i}. {r['filename']}**\n"
                details += f"- Similarity: {r['similarity']:.4f}\n"
                if 'caption' in r:
                    preview = r['caption'][:150] + "..." if len(r['caption']) > 150 else r['caption']
                    details += f"- Caption: {preview}\n\n"
                    
        return gallery, details
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def search_a3_enhanced(query, use_cache, use_two_stage):
    """Handler for Enhanced Approach 3."""
    if not query.strip():
        return [], "Please enter a query."
        
    try:
        eng = get_engine("A3_Enhanced")
        response = eng.search(
            query=query,
            top_k=NUM_RESULTS,
            use_cache=use_cache,
            use_two_stage=use_two_stage
        )
        
        results = response['results']
        perf = response['performance']
        
        gallery = []
        details = f"**Query:** {query}\n"
        details += f"**Performance:** {perf['total_time_ms']:.1f}ms | Cache: {'HIT' if perf['cache_hit'] else 'MISS'}\n"
        
        if 'retrieval_stats' in perf and perf['retrieval_stats']:
            stats = perf['retrieval_stats']
            details += f"**Stats:** Candidates: {stats.get('candidate_count', '?')} | Speedup: {stats.get('speedup_factor', 1):.1f}x\n\n"
        else:
            details += "\n"
            
        for i, r in enumerate(results, 1):
            if os.path.exists(r['path']):
                img = Image.open(r['path'])
                gallery.append((img, f"Score: {r['score']:.3f}"))
                
                details += f"**{i}. {r['filename']}**\n"
                details += f"- Score: {r['score']:.4f}\n"
                details += f"- Scene: {r.get('scene', '?')}\n"
                details += f"- Colors: {r.get('colors', '?')}\n\n"
                
        return gallery, details
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def search_a4_enhanced(query, use_cache, use_two_stage):
    """Handler for Enhanced Approach 4."""
    if not query.strip():
        return [], "Please enter a query."
        
    try:
        eng = get_engine("A4_Enhanced")
        response = eng.search(
            query=query,
            top_k=NUM_RESULTS,
            use_cache=use_cache,
            use_two_stage=use_two_stage
        )
        
        results = response['results']
        perf = response['performance']
        keywords = response.get('parsed_keywords', {})
        
        gallery = []
        details = f"**Query:** {query}\n"
        details += f"**Performance:** {perf['total_time_ms']:.1f}ms | Cache: {'HIT' if perf['cache_hit'] else 'MISS'}\n"
        
        if any(keywords.values()):
            parts = []
            for k, v in keywords.items():
                if v and k != 'keywords':
                    parts.append(f"{k}: {v}")
            if parts:
                details += f"**Parsed:** {', '.join(parts)}\n"
        
        details += "\n"
            
        for i, r in enumerate(results, 1):
            if os.path.exists(r['path']):
                img = Image.open(r['path'])
                gallery.append((img, f"Score: {r.get('score', 0):.3f}"))
                
                details += f"**{i}. {r['filename']}**\n"
                details += f"- Score: {r.get('score', 0):.4f}\n"
                if 'caption' in r:
                    preview = r['caption'][:100] + "..." if len(r['caption']) > 100 else r['caption']
                    details += f"- Caption: {preview}\n\n"
                    
        return gallery, details
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def create_demo():
    """Create the multi-tab Gradio interface."""
    
    with gr.Blocks(title="Fashion Search Hub", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# Fashion Search Hub")
        gr.Markdown("Compare 5 different retrieval approaches on the fashion dataset.")
        
        with gr.Tabs():
            
            # TAB 1: Approach 2 (Fine-tuned CLIP) - NEW!
            with gr.TabItem("Approach 2 (Fine-tuned)"):
                gr.Markdown("### Approach 2: Fine-tuned CLIP ViT-L/14")
                gr.Markdown("*Trained on fashion-specific colors, clothing, and environments*")
                with gr.Row():
                    with gr.Column(scale=1):
                        a2_query = gr.Textbox(
                            label="Query", 
                            placeholder="crimson red tailored blazer in modern office"
                        )
                        gr.Markdown("""
                        **Example queries:**
                        - crimson red tailored blazer
                        - dusty pink oversized hoodie
                        - matte black leather biker jacket
                        - emerald green silk blouse in botanical garden
                        """)
                        a2_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=1):
                        a2_log = gr.Markdown("Results will appear here.")
                a2_gallery = gr.Gallery(label="Results")
                
                a2_btn.click(search_a2, [a2_query], [a2_gallery, a2_log])
                a2_query.submit(search_a2, [a2_query], [a2_gallery, a2_log])
            
            # TAB 2: Approach 3 (Base)
            with gr.TabItem("Approach 3 (Hybrid)"):
                gr.Markdown("### Approach 3: CLIP + Color + Scene")
                with gr.Row():
                    with gr.Column(scale=1):
                        a3_query = gr.Textbox(label="Query", placeholder="red dress in park")
                        with gr.Accordion("Weights", open=False):
                            a3_cw = gr.Slider(0, 1, 0.3, label="Color Weight")
                            a3_sw = gr.Slider(0, 1, 0.2, label="Scene Weight")
                        a3_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=1):
                        a3_log = gr.Markdown("Results will appear here.")
                a3_gallery = gr.Gallery(label="Results")
                
                a3_btn.click(search_a3, [a3_query, a3_cw, a3_sw], [a3_gallery, a3_log])
                a3_query.submit(search_a3, [a3_query, a3_cw, a3_sw], [a3_gallery, a3_log])

            # TAB 3: Approach 4 (VLM Base)
            with gr.TabItem("Approach 4 (VLM)"):
                gr.Markdown("### Approach 4: InternVL3 Captions")
                with gr.Row():
                    with gr.Column(scale=1):
                        a4_query = gr.Textbox(label="Query", placeholder="elegant evening gown")
                        a4_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=1):
                        a4_log = gr.Markdown("Results will appear here.")
                a4_gallery = gr.Gallery(label="Results")
                
                a4_btn.click(search_a4, [a4_query], [a4_gallery, a4_log])
                a4_query.submit(search_a4, [a4_query], [a4_gallery, a4_log])

            # TAB 4: Enhanced Approach 3
            with gr.TabItem("Enhanced Appr 3 (Fast)"):
                gr.Markdown("### Enhanced A3: Two-Stage Hybrid")
                with gr.Row():
                    with gr.Column(scale=1):
                        e3_query = gr.Textbox(label="Query", placeholder="professional office attire")
                        with gr.Row():
                            e3_cache = gr.Checkbox(True, label="Use Cache")
                            e3_stage = gr.Checkbox(True, label="Two-Stage")
                        e3_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=1):
                        e3_log = gr.Markdown("Results will appear here.")
                e3_gallery = gr.Gallery(label="Results")
                
                e3_btn.click(search_a3_enhanced, [e3_query, e3_cache, e3_stage], [e3_gallery, e3_log])
                e3_query.submit(search_a3_enhanced, [e3_query, e3_cache, e3_stage], [e3_gallery, e3_log])

            # TAB 5: Enhanced Approach 4
            with gr.TabItem("Enhanced Appr 4 (Fast VLM)"):
                gr.Markdown("### Enhanced A4: Two-Stage VLM")
                with gr.Row():
                    with gr.Column(scale=1):
                        e4_query = gr.Textbox(label="Query", placeholder="casual summer outfit")
                        with gr.Row():
                            e4_cache = gr.Checkbox(True, label="Use Cache")
                            e4_stage = gr.Checkbox(True, label="Two-Stage")
                        e4_btn = gr.Button("Search", variant="primary")
                    with gr.Column(scale=1):
                        e4_log = gr.Markdown("Results will appear here.")
                e4_gallery = gr.Gallery(label="Results")
                
                e4_btn.click(search_a4_enhanced, [e4_query, e4_cache, e4_stage], [e4_gallery, e4_log])
                e4_query.submit(search_a4_enhanced, [e4_query, e4_cache, e4_stage], [e4_gallery, e4_log])

    return demo


if __name__ == '__main__':
    demo = create_demo()
    demo.launch(share=True)

