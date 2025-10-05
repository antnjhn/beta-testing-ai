"""
Character Generator Module for AI Video Generation System.
Generates consistent character reference images using text-to-image models.
"""

import os
import json
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from PIL import Image, ImageDraw, ImageFont
import torch
from diffusers import StableDiffusionPipeline, StableDiffusionXLPipeline
from diffusers import ControlNetModel, StableDiffusionControlNetPipeline
from diffusers import StableDiffusionImg2ImgPipeline
import requests
from loguru import logger
from .config import config


@dataclass
class CharacterView:
    """Character view information."""
    view_type: str  # front, side, three_quarter, back, expression
    image_path: str
    prompt: str
    seed: int
    confidence: float = 1.0


@dataclass
class CharacterReference:
    """Complete character reference information."""
    character_id: str
    name: str
    description: str
    views: List[CharacterView]
    reference_sheet_path: str
    face_embeddings: Optional[List[float]] = None


class CharacterGenerator:
    """Character reference generator using text-to-image models."""
    
    def __init__(self, model_name: str = None, use_local: bool = True):
        """Initialize character generator."""
        self.model_name = model_name or config.model.image_model
        self.use_local = use_local
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Initialize models
        self.pipeline = None
        self.controlnet_pipeline = None
        self.img2img_pipeline = None
        
        # Character consistency techniques
        self.character_embeddings = {}
        self.reference_images = {}
        
        logger.info(f"CharacterGenerator initialized with device: {self.device}")
    
    def load_models(self):
        """Load text-to-image models."""
        try:
            if self.use_local:
                self._load_local_models()
            else:
                self._setup_api_models()
            logger.info("Models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise
    
    def _load_local_models(self):
        """Load local Stable Diffusion models with fallback mechanisms."""
        # List of models to try in order of preference
        model_candidates = [
            self.model_name,
            "runwayml/stable-diffusion-v1-5",  # Reliable fallback
            "stabilityai/stable-diffusion-2-1",  # Alternative fallback
            "CompVis/stable-diffusion-v1-4"  # Last resort
        ]
        
        for model_candidate in model_candidates:
            try:
                logger.info(f"Attempting to load model: {model_candidate}")
                
                if "xl" in model_candidate.lower():
                    self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                        model_candidate,
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                        use_safetensors=True,
                        local_files_only=False,  # Allow downloading
                        resume_download=True  # Resume interrupted downloads
                    )
                else:
                    self.pipeline = StableDiffusionPipeline.from_pretrained(
                        model_candidate,
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                        use_safetensors=True,
                        local_files_only=False,
                        resume_download=True
                    )
                
                self.pipeline = self.pipeline.to(self.device)
                logger.info(f"Successfully loaded model: {model_candidate}")
                break
                
            except Exception as e:
                logger.warning(f"Failed to load {model_candidate}: {e}")
                if model_candidate == model_candidates[-1]:  # Last candidate
                    logger.error("All model loading attempts failed")
                    raise RuntimeError(f"Could not load any Stable Diffusion model. Last error: {e}")
                continue
        
        # Load ControlNet for consistency (optional)
        try:
            logger.info("Loading ControlNet for character consistency...")
            controlnet = ControlNetModel.from_pretrained(
                "lllyasviel/sd-controlnet-canny",
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                local_files_only=False,
                resume_download=True
            )
            self.controlnet_pipeline = StableDiffusionControlNetPipeline.from_pretrained(
                model_candidate,  # Use the successfully loaded model
                controlnet=controlnet,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            logger.info("ControlNet loaded successfully")
        except Exception as e:
            logger.warning(f"ControlNet not available: {e}")
        
        # Load img2img pipeline for consistency (optional)
        try:
            logger.info("Loading img2img pipeline...")
            self.img2img_pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(
                model_candidate,  # Use the successfully loaded model
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            ).to(self.device)
            logger.info("Img2img pipeline loaded successfully")
        except Exception as e:
            logger.warning(f"Img2img pipeline not available: {e}")
    
    def _setup_api_models(self):
        """Setup API-based models."""
        self.api_key = config.api.huggingface_api_key
        if not self.api_key:
            raise ValueError("HuggingFace API key required for API-based generation")
    
    def generate_character_views(self, character_info: Dict[str, Any], 
                               output_dir: str) -> CharacterReference:
        """Generate multiple views of a character."""
        character_id = character_info.get('id', 'unknown')
        name = character_info.get('name', 'Unknown')
        description = character_info.get('description', '')
        traits = character_info.get('traits', {})
        
        logger.info(f"Generating character views for: {name}")
        
        # Create output directory
        char_dir = Path(output_dir) / f"character_{character_id}"
        char_dir.mkdir(parents=True, exist_ok=True)
        
        # Generate different views
        views = []
        view_configs = self._get_view_configs(name, description, traits)
        
        for view_config in view_configs:
            try:
                view = self._generate_single_view(
                    character_id, name, description, traits, 
                    view_config, char_dir
                )
                if view:
                    views.append(view)
            except Exception as e:
                logger.error(f"Failed to generate {view_config['type']} view: {e}")
                continue
        
        # Create reference sheet
        reference_sheet_path = self._create_reference_sheet(
            character_id, name, views, char_dir
        )
        
        # Generate face embeddings for consistency
        face_embeddings = self._extract_face_embeddings(views)
        
        return CharacterReference(
            character_id=character_id,
            name=name,
            description=description,
            views=views,
            reference_sheet_path=reference_sheet_path,
            face_embeddings=face_embeddings
        )
    
    def _get_view_configs(self, name: str, description: str, traits: Dict) -> List[Dict]:
        """Get configuration for different character views."""
        base_prompt = self._build_base_prompt(name, description, traits)
        
        view_configs = [
            {
                'type': 'front',
                'prompt': f"{base_prompt}, front view, facing camera, professional headshot",
                'negative_prompt': "side view, back view, profile, blurry, low quality"
            },
            {
                'type': 'side',
                'prompt': f"{base_prompt}, side profile view, clean background",
                'negative_prompt': "front view, back view, three quarter view, blurry"
            },
            {
                'type': 'three_quarter',
                'prompt': f"{base_prompt}, three quarter view, 45 degree angle",
                'negative_prompt': "front view, side view, back view, blurry"
            },
            {
                'type': 'expression_happy',
                'prompt': f"{base_prompt}, smiling, happy expression, cheerful",
                'negative_prompt': "sad, angry, serious, frowning, blurry"
            },
            {
                'type': 'expression_serious',
                'prompt': f"{base_prompt}, serious expression, determined look",
                'negative_prompt': "smiling, happy, sad, angry, blurry"
            },
            {
                'type': 'full_body',
                'prompt': f"{base_prompt}, full body shot, standing pose, clean background",
                'negative_prompt': "close up, headshot, blurry, low quality"
            }
        ]
        
        return view_configs
    
    def _build_base_prompt(self, name: str, description: str, traits: Dict) -> str:
        """Build base prompt for character generation."""
        prompt_parts = [
            "professional character design",
            "high quality, detailed",
            "cinematic lighting",
            "clean background"
        ]
        
        # Add character name
        if name:
            prompt_parts.append(f"character named {name}")
        
        # Add description
        if description:
            prompt_parts.append(description)
        
        # Add traits
        if traits:
            trait_descriptions = []
            for trait, count in traits.items():
                if count > 0:  # Only include traits that appear multiple times
                    trait_descriptions.append(trait)
            
            if trait_descriptions:
                prompt_parts.append(f"personality traits: {', '.join(trait_descriptions)}")
        
        return ", ".join(prompt_parts)
    
    def _generate_single_view(self, character_id: str, name: str, description: str,
                            traits: Dict, view_config: Dict, output_dir: Path) -> Optional[CharacterView]:
        """Generate a single character view."""
        view_type = view_config['type']
        prompt = view_config['prompt']
        negative_prompt = view_config.get('negative_prompt', '')
        
        logger.info(f"Generating {view_type} view for {name}")
        
        try:
            if self.use_local and self.pipeline:
                image = self._generate_local(prompt, negative_prompt)
            else:
                image = self._generate_api(prompt, negative_prompt)
            
            if image is None:
                return None
            
            # Save image
            image_path = output_dir / f"{view_type}.png"
            image.save(image_path)
            
            return CharacterView(
                view_type=view_type,
                image_path=str(image_path),
                prompt=prompt,
                seed=hash(prompt) % 2**32,  # Deterministic seed
                confidence=1.0
            )
            
        except Exception as e:
            logger.error(f"Failed to generate {view_type} view: {e}")
            return None
    
    def _generate_local(self, prompt: str, negative_prompt: str) -> Optional[Image.Image]:
        """Generate image using local model."""
        try:
            generator = torch.Generator(device=self.device).manual_seed(hash(prompt) % 2**32)
            
            result = self.pipeline(
                prompt=prompt,
                negative_prompt=negative_prompt,
                num_inference_steps=20,
                guidance_scale=7.5,
                width=config.model.image_resolution,
                height=config.model.image_resolution,
                generator=generator
            )
            
            return result.images[0]
            
        except Exception as e:
            logger.error(f"Local generation failed: {e}")
            return None
    
    def _generate_api(self, prompt: str, negative_prompt: str) -> Optional[Image.Image]:
        """Generate image using API with timeout and retry logic."""
        import io
        
        # List of API endpoints to try
        api_endpoints = [
            f"https://api-inference.huggingface.co/models/{self.model_name}",
            "https://api-inference.huggingface.co/models/runwayml/stable-diffusion-v1-5",
            "https://api-inference.huggingface.co/models/stabilityai/stable-diffusion-2-1"
        ]
        
        for api_url in api_endpoints:
            try:
                logger.info(f"Attempting API generation with: {api_url}")
                headers = {"Authorization": f"Bearer {self.api_key}"}
                
                payload = {
                    "inputs": prompt,
                    "parameters": {
                        "negative_prompt": negative_prompt,
                        "width": config.model.image_resolution,
                        "height": config.model.image_resolution,
                        "num_inference_steps": 20,
                        "guidance_scale": 7.5
                    }
                }
                
                # Add timeout and retry logic
                response = requests.post(
                    api_url, 
                    headers=headers, 
                    json=payload,
                    timeout=config.api.request_timeout
                )
                response.raise_for_status()
                
                # Convert response to PIL Image
                image = Image.open(io.BytesIO(response.content))
                logger.info(f"API generation successful with: {api_url}")
                return image
                
            except requests.exceptions.Timeout:
                logger.warning(f"Timeout for API endpoint: {api_url}")
                continue
            except requests.exceptions.RequestException as e:
                logger.warning(f"API request failed for {api_url}: {e}")
                continue
            except Exception as e:
                logger.warning(f"Unexpected error for {api_url}: {e}")
                continue
        
        logger.error("All API generation attempts failed")
        return None
    
    def _create_reference_sheet(self, character_id: str, name: str, 
                              views: List[CharacterView], output_dir: Path) -> str:
        """Create a reference sheet combining all character views."""
        if not views:
            return ""
        
        # Calculate grid layout
        num_views = len(views)
        cols = min(3, num_views)
        rows = (num_views + cols - 1) // cols
        
        # Calculate image size
        img_size = 512
        sheet_width = cols * img_size
        sheet_height = rows * img_size + 100  # Extra space for title
        
        # Create reference sheet
        sheet = Image.new('RGB', (sheet_width, sheet_height), 'white')
        draw = ImageDraw.Draw(sheet)
        
        # Add title
        try:
            font = ImageFont.truetype("arial.ttf", 24)
        except:
            font = ImageFont.load_default()
        
        title = f"Character Reference: {name}"
        title_bbox = draw.textbbox((0, 0), title, font=font)
        title_width = title_bbox[2] - title_bbox[0]
        title_x = (sheet_width - title_width) // 2
        draw.text((title_x, 20), title, fill='black', font=font)
        
        # Add images
        for i, view in enumerate(views):
            try:
                img = Image.open(view.image_path)
                img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
                
                row = i // cols
                col = i % cols
                x = col * img_size
                y = row * img_size + 80  # Offset for title
                
                sheet.paste(img, (x, y))
                
                # Add view type label
                label = view.view_type.replace('_', ' ').title()
                label_bbox = draw.textbbox((0, 0), label, font=font)
                label_width = label_bbox[2] - label_bbox[0]
                label_x = x + (img_size - label_width) // 2
                draw.text((label_x, y + img_size - 30), label, fill='white', font=font)
                
            except Exception as e:
                logger.error(f"Failed to add view {view.view_type} to reference sheet: {e}")
                continue
        
        # Save reference sheet
        reference_path = output_dir / "reference_sheet.png"
        sheet.save(reference_path)
        
        return str(reference_path)
    
    def _extract_face_embeddings(self, views: List[CharacterView]) -> Optional[List[float]]:
        """Extract face embeddings for character consistency."""
        try:
            # This would integrate with face recognition library
            # For now, return None - will be implemented in storyboard analyzer
            return None
        except Exception as e:
            logger.error(f"Failed to extract face embeddings: {e}")
            return None
    
    def ensure_character_consistency(self, character_id: str, 
                                   reference_images: List[str],
                                   new_prompt: str) -> Optional[Image.Image]:
        """Generate new image maintaining character consistency."""
        if not reference_images:
            return self._generate_local(new_prompt, "")
        
        try:
            # Use img2img pipeline with reference image
            reference_img = Image.open(reference_images[0])
            
            result = self.img2img_pipeline(
                prompt=new_prompt,
                image=reference_img,
                strength=0.7,  # Balance between reference and new prompt
                num_inference_steps=20,
                guidance_scale=7.5
            )
            
            return result.images[0]
            
        except Exception as e:
            logger.error(f"Character consistency generation failed: {e}")
            return None
    
    def batch_generate_characters(self, characters: List[Dict[str, Any]], 
                                output_dir: str) -> List[CharacterReference]:
        """Generate character references for multiple characters."""
        logger.info(f"Batch generating {len(characters)} characters")
        
        references = []
        for i, character in enumerate(characters):
            try:
                logger.info(f"Generating character {i+1}/{len(characters)}: {character.get('name', 'Unknown')}")
                reference = self.generate_character_views(character, output_dir)
                references.append(reference)
            except Exception as e:
                logger.error(f"Failed to generate character {character.get('name', 'Unknown')}: {e}")
                continue
        
        return references
    
    def create_character_lora(self, character_reference: CharacterReference, 
                            output_path: str) -> bool:
        """Create LoRA adapter for character consistency."""
        try:
            # This would implement LoRA training for character consistency
            # For now, just save reference data
            lora_data = {
                'character_id': character_reference.character_id,
                'name': character_reference.name,
                'description': character_reference.description,
                'reference_images': [view.image_path for view in character_reference.views],
                'face_embeddings': character_reference.face_embeddings
            }
            
            with open(output_path, 'w') as f:
                json.dump(lora_data, f, indent=2)
            
            logger.info(f"Character LoRA data saved to: {output_path}")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create character LoRA: {e}")
            return False


# Example usage and testing
if __name__ == "__main__":
    generator = CharacterGenerator()
    
    # Test character generation
    test_character = {
        'id': 'test_001',
        'name': 'John Smith',
        'description': 'A confident businessman in his 40s, wearing a suit',
        'traits': {'confident': 3, 'intelligent': 2, 'serious': 1}
    }
    
    try:
        generator.load_models()
        reference = generator.generate_character_views(test_character, "./test_output")
        print(f"Generated character reference: {reference.name}")
        print(f"Views created: {len(reference.views)}")
        print(f"Reference sheet: {reference.reference_sheet_path}")
    except Exception as e:
        print(f"Error: {e}")
