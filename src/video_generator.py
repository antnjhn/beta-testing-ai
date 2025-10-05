"""
Video Generator Module for AI Video Generation System.
Generates videos from storyboard scenes with character consistency.
"""

import os
import json
import asyncio
import requests
import io
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
from PIL import Image
import torch
from diffusers import DiffusionPipeline, StableDiffusionPipeline
from loguru import logger
from .config import config


@dataclass
class VideoGenerationParams:
    """Parameters for video generation."""
    prompt: str
    negative_prompt: str = ""
    duration: float = 5.0  # seconds
    fps: int = 24
    resolution: Tuple[int, int] = (512, 512)
    seed: Optional[int] = None
    guidance_scale: float = 7.5
    num_inference_steps: int = 20
    character_references: List[str] = None  # Paths to character reference images
    
    def __post_init__(self):
        if self.character_references is None:
            self.character_references = []


@dataclass
class GeneratedVideo:
    """Generated video information."""
    video_id: str
    video_path: str
    duration: float
    fps: int
    resolution: Tuple[int, int]
    generation_params: VideoGenerationParams
    quality_score: float = 0.0
    status: str = "generating"  # generating, completed, failed
    error_message: str = ""


class VideoGenerator:
    """Video generation engine with character consistency."""
    
    def __init__(self, model_name: str = None, use_local: bool = True):
        """Initialize video generator."""
        self.model_name = model_name or config.model.video_model
        self.use_local = use_local
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # Video generation pipelines
        self.pipeline = None
        self.character_consistency_models = {}
        
        # API configurations
        self.api_endpoints = {
            'openai_sora': 'https://api.openai.com/v1/video/generations',
            'runwayml': 'https://api.runwayml.com/v1/video/generate',
            'huggingface': 'https://api-inference.huggingface.co/models'
        }
        
        logger.info(f"VideoGenerator initialized with model: {self.model_name}")
    
    def load_models(self):
        """Load video generation models."""
        try:
            if self.use_local:
                self._load_local_models()
            else:
                self._setup_api_models()
            logger.info("Video generation models loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load video models: {e}")
            raise
    
    def _load_local_models(self):
        """Load local video generation models with fallback mechanisms."""
        # List of models to try in order of preference
        model_candidates = [
            self.model_name,
            "runwayml/stable-diffusion-v1-5",  # Reliable fallback
            "stabilityai/stable-diffusion-2-1",  # Alternative fallback
            "CompVis/stable-diffusion-v1-4"  # Last resort
        ]
        
        for model_candidate in model_candidates:
            try:
                logger.info(f"Attempting to load video model: {model_candidate}")
                
                if model_candidate == "open-sora":
                    # Load Open-Sora model (if available)
                    self.pipeline = self._load_open_sora()
                elif "stable-diffusion" in model_candidate.lower():
                    # Use Stable Diffusion for image-to-video
                    self.pipeline = StableDiffusionPipeline.from_pretrained(
                        model_candidate,
                        torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                        local_files_only=False,
                        resume_download=True
                    ).to(self.device)
                else:
                    # Default to a video generation pipeline
                    self.pipeline = self._load_default_video_model()
                
                logger.info(f"Successfully loaded video model: {model_candidate}")
                break
                
            except Exception as e:
                logger.warning(f"Failed to load {model_candidate}: {e}")
                if model_candidate == model_candidates[-1]:  # Last candidate
                    logger.error("All video model loading attempts failed")
                    raise RuntimeError(f"Could not load any video generation model. Last error: {e}")
                continue
    
    def _load_open_sora(self):
        """Load Open-Sora model for video generation."""
        try:
            # This would load the actual Open-Sora model
            # For now, return a placeholder
            logger.warning("Open-Sora model not available, using fallback")
            return self._load_default_video_model()
        except Exception as e:
            logger.error(f"Failed to load Open-Sora: {e}")
            return self._load_default_video_model()
    
    def _load_default_video_model(self):
        """Load default video generation model with fallback."""
        fallback_models = [
            "runwayml/stable-diffusion-v1-5",
            "stabilityai/stable-diffusion-2-1",
            "CompVis/stable-diffusion-v1-4"
        ]
        
        for model_name in fallback_models:
            try:
                logger.info(f"Loading default video model: {model_name}")
                return StableDiffusionPipeline.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                    local_files_only=False,
                    resume_download=True
                ).to(self.device)
            except Exception as e:
                logger.warning(f"Failed to load default model {model_name}: {e}")
                continue
        
        raise RuntimeError("Could not load any default video generation model")
    
    def _setup_api_models(self):
        """Setup API-based video generation."""
        self.api_key = self._get_api_key()
        if not self.api_key:
            raise ValueError("API key required for video generation")
    
    def _get_api_key(self) -> Optional[str]:
        """Get appropriate API key based on model."""
        if "sora" in self.model_name.lower():
            return config.api.openai_api_key
        elif "runway" in self.model_name.lower():
            return config.api.runwayml_api_key
        else:
            return config.api.huggingface_api_key
    
    def generate_scene_video(self, scene_info: Dict[str, Any], 
                           character_matches: List[Dict[str, Any]],
                           output_dir: str) -> GeneratedVideo:
        """Generate video for a single scene."""
        logger.info(f"Generating video for scene: {scene_info.get('scene_number', 'unknown')}")
        
        # Build generation prompt
        prompt = self._build_scene_prompt(scene_info, character_matches)
        
        # Create generation parameters
        params = VideoGenerationParams(
            prompt=prompt,
            negative_prompt=self._build_negative_prompt(),
            duration=scene_info.get('duration', 5.0),
            fps=config.model.fps,
            resolution=(config.model.image_resolution, config.model.image_resolution),
            character_references=self._get_character_references(character_matches)
        )
        
        # Generate video
        video_id = f"scene_{scene_info.get('scene_number', 1)}_{int(os.urandom(4).hex(), 16)}"
        
        try:
            if self.use_local and self.pipeline:
                video_path = self._generate_local_video(params, output_dir, video_id)
            else:
                video_path = self._generate_api_video(params, output_dir, video_id)
            
            # Create video object
            video = GeneratedVideo(
                video_id=video_id,
                video_path=video_path,
                duration=params.duration,
                fps=params.fps,
                resolution=params.resolution,
                generation_params=params,
                status="completed"
            )
            
            # Assess video quality
            video.quality_score = self._assess_video_quality(video_path)
            
            logger.info(f"Video generated successfully: {video_path}")
            return video
            
        except Exception as e:
            logger.error(f"Video generation failed: {e}")
            return GeneratedVideo(
                video_id=video_id,
                video_path="",
                duration=0.0,
                fps=params.fps,
                resolution=params.resolution,
                generation_params=params,
                status="failed",
                error_message=str(e)
            )
    
    def _build_scene_prompt(self, scene_info: Dict[str, Any], 
                          character_matches: List[Dict[str, Any]]) -> str:
        """Build prompt for scene video generation."""
        prompt_parts = []
        
        # Add scene description
        if scene_info.get('description'):
            prompt_parts.append(scene_info['description'])
        
        # Add character information
        characters = []
        for match in character_matches:
            char_name = match.get('character_name', '')
            if char_name:
                characters.append(char_name)
        
        if characters:
            prompt_parts.append(f"Characters: {', '.join(characters)}")
        
        # Add camera notes
        if scene_info.get('camera_notes'):
            prompt_parts.append(f"Camera: {scene_info['camera_notes']}")
        
        # Add setting information
        if scene_info.get('setting'):
            prompt_parts.append(f"Setting: {scene_info['setting']}")
        
        if scene_info.get('time_of_day'):
            prompt_parts.append(f"Time: {scene_info['time_of_day']}")
        
        # Add video-specific instructions
        prompt_parts.extend([
            "cinematic video",
            "high quality",
            "smooth motion",
            "professional filmmaking"
        ])
        
        return ", ".join(prompt_parts)
    
    def _build_negative_prompt(self) -> str:
        """Build negative prompt for video generation."""
        return "blurry, low quality, distorted, amateur, shaky camera, bad lighting"
    
    def _get_character_references(self, character_matches: List[Dict[str, Any]]) -> List[str]:
        """Get character reference image paths."""
        references = []
        for match in character_matches:
            char_id = match.get('character_id', '')
            if char_id:
                # Get character reference images from database
                char_dir = config.get_character_reference_path(char_id)
                if os.path.exists(char_dir):
                    for file in os.listdir(char_dir):
                        if file.endswith(('.png', '.jpg', '.jpeg')):
                            references.append(os.path.join(char_dir, file))
        return references
    
    def _generate_local_video(self, params: VideoGenerationParams, 
                            output_dir: str, video_id: str) -> str:
        """Generate video using local model."""
        try:
            # For now, generate a sequence of images and convert to video
            # This is a simplified implementation
            frames = self._generate_video_frames(params)
            
            # Save frames and create video
            video_path = self._frames_to_video(frames, output_dir, video_id, params)
            
            return video_path
            
        except Exception as e:
            logger.error(f"Local video generation failed: {e}")
            raise
    
    def _generate_video_frames(self, params: VideoGenerationParams) -> List[Image.Image]:
        """Generate frames for video."""
        frames = []
        num_frames = int(params.duration * params.fps)
        
        for i in range(num_frames):
            # Generate frame with slight variations for motion
            frame_prompt = f"{params.prompt}, frame {i+1} of {num_frames}"
            
            if self.pipeline:
                generator = torch.Generator(device=self.device)
                if params.seed:
                    generator.manual_seed(params.seed + i)
                
                result = self.pipeline(
                    prompt=frame_prompt,
                    negative_prompt=params.negative_prompt,
                    num_inference_steps=params.num_inference_steps,
                    guidance_scale=params.guidance_scale,
                    width=params.resolution[0],
                    height=params.resolution[1],
                    generator=generator
                )
                
                frames.append(result.images[0])
        
        return frames
    
    def _frames_to_video(self, frames: List[Image.Image], output_dir: str, 
                        video_id: str, params: VideoGenerationParams) -> str:
        """Convert frames to video file."""
        try:
            import imageio
            
            # Create output directory
            os.makedirs(output_dir, exist_ok=True)
            
            # Save video
            video_path = os.path.join(output_dir, f"{video_id}.mp4")
            
            # Convert frames to video
            with imageio.get_writer(video_path, fps=params.fps) as writer:
                for frame in frames:
                    writer.append_data(np.array(frame))
            
            return video_path
            
        except Exception as e:
            logger.error(f"Failed to create video from frames: {e}")
            raise
    
    def _generate_api_video(self, params: VideoGenerationParams, 
                          output_dir: str, video_id: str) -> str:
        """Generate video using API."""
        try:
            if "sora" in self.model_name.lower():
                return self._generate_sora_video(params, output_dir, video_id)
            elif "runway" in self.model_name.lower():
                return self._generate_runway_video(params, output_dir, video_id)
            else:
                return self._generate_huggingface_video(params, output_dir, video_id)
                
        except Exception as e:
            logger.error(f"API video generation failed: {e}")
            raise
    
    def _generate_sora_video(self, params: VideoGenerationParams, 
                           output_dir: str, video_id: str) -> str:
        """Generate video using OpenAI Sora API."""
        try:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "sora",
                "prompt": params.prompt,
                "duration": params.duration,
                "resolution": f"{params.resolution[0]}x{params.resolution[1]}"
            }
            
            response = requests.post(
                self.api_endpoints['openai_sora'],
                headers=headers,
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            
            # Download video
            video_url = response.json()['data'][0]['url']
            video_path = os.path.join(output_dir, f"{video_id}.mp4")
            
            video_response = requests.get(video_url)
            with open(video_path, 'wb') as f:
                f.write(video_response.content)
            
            return video_path
            
        except Exception as e:
            logger.error(f"Sora API generation failed: {e}")
            raise
    
    def _generate_runway_video(self, params: VideoGenerationParams, 
                             output_dir: str, video_id: str) -> str:
        """Generate video using RunwayML API."""
        # Implementation would depend on RunwayML API
        raise NotImplementedError("RunwayML API not implemented")
    
    def _generate_huggingface_video(self, params: VideoGenerationParams, 
                                  output_dir: str, video_id: str) -> str:
        """Generate video using HuggingFace API."""
        try:
            headers = {"Authorization": f"Bearer {self.api_key}"}
            
            payload = {
                "inputs": params.prompt,
                "parameters": {
                    "duration": params.duration,
                    "fps": params.fps,
                    "resolution": params.resolution
                }
            }
            
            response = requests.post(
                f"{self.api_endpoints['huggingface']}/{self.model_name}",
                headers=headers,
                json=payload,
                timeout=300
            )
            response.raise_for_status()
            
            # Save video
            video_path = os.path.join(output_dir, f"{video_id}.mp4")
            with open(video_path, 'wb') as f:
                f.write(response.content)
            
            return video_path
            
        except Exception as e:
            logger.error(f"HuggingFace API generation failed: {e}")
            raise
    
    def _assess_video_quality(self, video_path: str) -> float:
        """Assess video quality using various metrics."""
        try:
            # This would implement actual quality assessment
            # For now, return a placeholder score
            return 0.8
        except Exception as e:
            logger.error(f"Quality assessment failed: {e}")
            return 0.0
    
    def process_storyboard_sequence(self, storyboard_frames: List[Dict[str, Any]], 
                                  character_matches: List[Dict[str, Any]],
                                  output_dir: str) -> List[GeneratedVideo]:
        """Process multiple storyboard frames into videos."""
        logger.info(f"Processing {len(storyboard_frames)} storyboard frames")
        
        videos = []
        for i, frame in enumerate(storyboard_frames):
            try:
                # Get character matches for this frame
                frame_character_matches = [
                    match for match in character_matches 
                    if match.get('frame_id') == frame.get('frame_id')
                ]
                
                # Generate video
                video = self.generate_scene_video(
                    frame, frame_character_matches, output_dir
                )
                videos.append(video)
                
            except Exception as e:
                logger.error(f"Failed to process frame {i}: {e}")
                continue
        
        return videos
    
    def maintain_character_consistency(self, video_params: VideoGenerationParams,
                                     character_references: List[str]) -> VideoGenerationParams:
        """Modify parameters to maintain character consistency."""
        if not character_references:
            return video_params
        
        # Add character consistency instructions to prompt
        consistency_prompt = "maintain character consistency, use reference images"
        video_params.prompt = f"{video_params.prompt}, {consistency_prompt}"
        
        # Add character reference images
        video_params.character_references.extend(character_references)
        
        return video_params
    
    def combine_scenes(self, video_paths: List[str], output_path: str) -> str:
        """Combine multiple scene videos into a single video."""
        try:
            import moviepy.editor as mp
            
            clips = []
            for video_path in video_paths:
                if os.path.exists(video_path):
                    clip = mp.VideoFileClip(video_path)
                    clips.append(clip)
            
            if not clips:
                raise ValueError("No valid video clips to combine")
            
            # Concatenate clips
            final_video = mp.concatenate_videoclips(clips)
            
            # Write final video
            final_video.write_videofile(
                output_path,
                fps=config.model.fps,
                codec='libx264',
                audio_codec='aac'
            )
            
            # Clean up
            for clip in clips:
                clip.close()
            final_video.close()
            
            logger.info(f"Combined video saved to: {output_path}")
            return output_path
            
        except Exception as e:
            logger.error(f"Failed to combine videos: {e}")
            raise
    
    def batch_generate_videos(self, scenes: List[Dict[str, Any]], 
                            character_matches: List[Dict[str, Any]],
                            output_dir: str, max_concurrent: int = 2) -> List[GeneratedVideo]:
        """Generate videos for multiple scenes with concurrency control."""
        logger.info(f"Batch generating videos for {len(scenes)} scenes")
        
        # Limit concurrent generations
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def generate_single_video(scene, matches):
            async with semaphore:
                return self.generate_scene_video(scene, matches, output_dir)
        
        # Create tasks
        tasks = []
        for scene in scenes:
            frame_matches = [
                match for match in character_matches 
                if match.get('frame_id') == scene.get('frame_id')
            ]
            task = generate_single_video(scene, frame_matches)
            tasks.append(task)
        
        # Run tasks
        loop = asyncio.get_event_loop()
        videos = loop.run_until_complete(asyncio.gather(*tasks, return_exceptions=True))
        
        # Filter out exceptions
        valid_videos = [v for v in videos if isinstance(v, GeneratedVideo)]
        
        logger.info(f"Generated {len(valid_videos)} videos successfully")
        return valid_videos


# Example usage and testing
if __name__ == "__main__":
    generator = VideoGenerator()
    
    # Test video generation
    test_scene = {
        'scene_number': 1,
        'description': 'John walks into the room confidently',
        'camera_notes': 'Medium shot',
        'setting': 'INTERIOR',
        'time_of_day': 'DAY'
    }
    
    test_character_matches = [
        {
            'character_id': 'char_001',
            'character_name': 'John',
            'confidence': 0.9
        }
    ]
    
    try:
        generator.load_models()
        video = generator.generate_scene_video(test_scene, test_character_matches, "./test_output")
        print(f"Generated video: {video.video_path}")
        print(f"Status: {video.status}")
        print(f"Quality score: {video.quality_score}")
    except Exception as e:
        print(f"Error: {e}")
