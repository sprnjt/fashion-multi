"""
Gradio web demo for VLM-based fashion retrieval.
Provides a visual interface for searching using captions.
"""

import gradio as gr
import os
import sys
from PIL import Image

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from approach4_vlm.search_engine import VLMSearchEngine


# Global search engine instance
search_engine = None


def initialize_engine():
    """Initialize the search engine."""
    global search_engine
    
    if search_engine is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        db_dir = os.path.join(script_dir, "vectordb-vlm")
        
        if not os.path.exists(db_dir):
            raise ValueError(
                "Vector database not found. Please run index_images.py first."
            )
        
        search_engine = VLMSearchEngine(
            persist_directory=db_dir,
            collection_name="fashion_captions"
        )
    
    return search_engine


def search_images(query: str, top_k: int = 5):
    """
    Search for images matching the query.
    
    Returns:
        Gallery of images with captions
    """
    if not query or not query.strip():
        return [], "Please enter a search query."
    
    try:
        engine = initialize_engine()
        results = engine.search(query.strip(), top_k=top_k, include_captions=True)
        
        if not results:
            return [], "No results found."
        
        # Prepare gallery data
        gallery_items = []
        details_text = []
        
        for r in results:
            image_path = r.get('path', '')
            
            if os.path.exists(image_path):
                try:
                    img = Image.open(image_path)
                    caption_preview = r.get('caption', '')[:100] + "..." if len(r.get('caption', '')) > 100 else r.get('caption', '')
                    gallery_items.append((img, f"[{r['rank']}] Sim: {r['similarity']:.3f}"))
                    
                    details_text.append(
                        f"**[{r['rank']}] {r['filename']}**\n"
                        f"Similarity: {r['similarity']:.4f}\n"
                        f"Caption: {r.get('caption', 'N/A')}\n"
                    )
                except Exception as e:
                    details_text.append(f"Error loading {r['filename']}: {e}")
        
        details_md = "\n---\n".join(details_text)
        return gallery_items, details_md
        
    except Exception as e:
        return [], f"Error: {str(e)}"


def get_sample_queries():
    """Return sample queries for the demo."""
    return [
        "A person in a bright yellow raincoat",
        "Professional business attire",
        "Casual weekend outfit",
        "Someone wearing blue on an urban street",
        "Elegant formal dress",
        "Sporty athletic clothing",
        "Colorful vibrant outfit",
        "Person in a jacket outdoors",
    ]


def create_demo():
    """Create the Gradio demo interface."""
    
    with gr.Blocks(
        title="VLM Fashion Search (Approach 4)",
        theme=gr.themes.Soft()
    ) as demo:
        
        gr.Markdown("""
        # 🔍 VLM Fashion Image Search (Approach 4)
        
        This demo uses **InternVL3-1B** to generate detailed captions for each image,
        then performs semantic search by matching your query against stored captions.
        
        ### How it works:
        1. Each image has a pre-generated detailed caption describing clothing, colors, style, and setting
        2. Your search query is compared against all captions using text embeddings
        3. Images with the most similar captions are returned
        
        **Tip:** Try descriptive queries like "person wearing a red dress at a formal event"
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                query_input = gr.Textbox(
                    label="Search Query",
                    placeholder="Describe the fashion image you're looking for...",
                    lines=2
                )
                
                with gr.Row():
                    top_k_slider = gr.Slider(
                        minimum=1,
                        maximum=20,
                        value=5,
                        step=1,
                        label="Number of Results"
                    )
                    search_btn = gr.Button("🔍 Search", variant="primary")
                
                gr.Markdown("### Sample Queries")
                sample_queries = gr.Examples(
                    examples=[[q] for q in get_sample_queries()],
                    inputs=[query_input],
                    label=""
                )
        
        with gr.Row():
            with gr.Column(scale=2):
                gallery = gr.Gallery(
                    label="Search Results",
                    show_label=True,
                    columns=5,
                    rows=2,
                    height="auto",
                    object_fit="contain"
                )
            
            with gr.Column(scale=1):
                details = gr.Markdown(
                    label="Result Details",
                    value="Search results will appear here with captions..."
                )
        
        # Event handlers
        search_btn.click(
            fn=search_images,
            inputs=[query_input, top_k_slider],
            outputs=[gallery, details]
        )
        
        query_input.submit(
            fn=search_images,
            inputs=[query_input, top_k_slider],
            outputs=[gallery, details]
        )
        
        gr.Markdown("""
        ---
        **Approach 4: Vision-Language Models**
        
        This approach generates detailed captions first, then performs text-based search.
        
        | Pros | Cons |
        |------|------|
        | Rich semantic understanding | Slower (caption generation) |
        | Handles complex queries | Captions may miss details |
        | Explainable results | Large model requirements |
        
        Built with InternVL3-1B + ChromaDB + Gradio
        """)
    
    return demo


def main():
    """Run the demo server."""
    print("="*60)
    print("VLM Fashion Search Demo (Approach 4)")
    print("="*60)
    
    # Pre-initialize the search engine
    try:
        initialize_engine()
        print("Search engine initialized successfully!")
    except Exception as e:
        print(f"Warning: {e}")
        print("The demo will try to initialize when first search is made.")
    
    # Create and launch demo
    demo = create_demo()
    demo.launch(
        server_name="0.0.0.0",
        server_port=7861,
        share=False,
        show_error=True
    )


if __name__ == "__main__":
    main()
