"""
Caption generation module using InternVL3-1B for detailed
fashion-focused image descriptions.
"""

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText
from typing import List, Optional, Dict
import os


class CaptionGenerator:
    """Generate detailed captions for fashion images using InternVL3-1B."""
    
    def __init__(self, model_name: str = "OpenGVLab/InternVL3-1B-hf", device: str = None):
        """
        Initialize the caption generator.
        
        Args:
            model_name: HuggingFace model identifier (use -hf variant)
            device: 'cuda' or 'cpu', auto-detected if None
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        print(f"Loading InternVL3-1B on {self.device}...")
        
        # Load processor and model using the HuggingFace native API
        self.processor = AutoProcessor.from_pretrained(
            model_name,
            trust_remote_code=True
        )
        
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16 if self.device == 'cuda' else torch.float32,
            trust_remote_code=True,
            low_cpu_mem_usage=True
        ).to(self.device).eval()
        
        print("Caption generator initialized.")
    
    def generate_caption(
        self, 
        image_path: str,
        prompt: str = None,
        max_new_tokens: int = 256
    ) -> str:
        """
        Generate a detailed fashion-focused caption for an image.
        
        Args:
            image_path: Path to the image file
            prompt: Custom prompt (uses fashion-specific default if None)
            max_new_tokens: Maximum tokens in generated caption
            
        Returns:
            Generated caption string
        """
        if prompt is None:
            prompt = """Describe this fashion image in detail. Include:
1. Clothing items (type, color, style, pattern)
2. Person's overall style/vibe (casual, formal, sporty, elegant, etc.)
3. Environment/setting (indoor, outdoor, street, office, etc.)
4. Any accessories visible
Be specific about colors and clothing details."""
        
        try:
            # Load image
            image = Image.open(image_path).convert('RGB')
            
            # Create conversation format for InternVL3
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # Apply chat template
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            # Process inputs
            inputs = self.processor(
                text=[text],
                images=[image],
                return_tensors="pt",
                padding=True
            ).to(self.device)
            
            # Handle dtype for GPU
            if self.device == 'cuda':
                if hasattr(inputs, 'pixel_values') and inputs.pixel_values is not None:
                    inputs['pixel_values'] = inputs['pixel_values'].to(torch.bfloat16)
            
            # Generate
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False
                )
            
            # Decode response (remove input tokens)
            generated_ids_trimmed = generated_ids[:, inputs['input_ids'].shape[1]:]
            response = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True
            )[0]
            
            return response.strip()
            
        except Exception as e:
            print(f"Error generating caption for {image_path}: {e}")
            return f"Error: Could not generate caption - {str(e)}"
    
    def generate_batch_captions(
        self,
        image_paths: List[str],
        prompt: str = None,
        max_new_tokens: int = 256
    ) -> List[Dict[str, str]]:
        """
        Generate captions for multiple images.
        
        Args:
            image_paths: List of paths to image files
            prompt: Custom prompt for all images
            max_new_tokens: Maximum tokens per caption
            
        Returns:
            List of dicts with 'path' and 'caption' keys
        """
        results = []
        
        for path in image_paths:
            caption = self.generate_caption(path, prompt, max_new_tokens)
            results.append({
                'path': path,
                'caption': caption
            })
        
        return results


def test_caption_generator():
    """Test the caption generator with a sample image."""
    import sys
    
    # Check for image path argument
    if len(sys.argv) > 1:
        image_path = sys.argv[1]
    else:
        # Use first image from fashion-data
        fashion_dir = os.path.join(os.path.dirname(__file__), "..", "fashion-data")
        images = [f for f in os.listdir(fashion_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]
        if images:
            image_path = os.path.join(fashion_dir, images[0])
        else:
            print("No images found in fashion-data directory")
            return
    
    print(f"Testing caption generation for: {image_path}")
    
    generator = CaptionGenerator()
    caption = generator.generate_caption(image_path)
    
    print("\n" + "="*60)
    print("Generated Caption:")
    print("="*60)
    print(caption)
    print("="*60)


if __name__ == "__main__":
    test_caption_generator()
