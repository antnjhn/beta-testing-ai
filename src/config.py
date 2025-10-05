"""
Configuration management for AI Video Generation System.
Handles environment variables, model settings, and API configurations.
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass
from dotenv import load_dotenv
from loguru import logger

# Load environment variables
load_dotenv()


@dataclass
class ModelConfig:
    """Configuration for AI models."""
    video_model: str = "open-sora"
    image_model: str = "runwayml/stable-diffusion-v1-5"
    face_model: str = "Facenet"
    nlp_model: str = "en_core_web_sm"
    
    # Model parameters
    image_resolution: int = 512
    video_quality: str = "high"
    max_frames: int = 120
    fps: int = 24


@dataclass
class APIConfig:
    """Configuration for external APIs."""
    openai_api_key: Optional[str] = None
    huggingface_api_key: Optional[str] = None
    runwayml_api_key: Optional[str] = None
    
    # Rate limiting
    max_concurrent_videos: int = 2
    max_concurrent_images: int = 4
    request_timeout: int = 300


@dataclass
class PathConfig:
    """Configuration for file paths and directories."""
    projects_dir: str = "./data/projects"
    characters_dir: str = "./data/characters"
    videos_dir: str = "./data/videos"
    models_dir: str = "./models"
    logs_dir: str = "./logs"
    
    def __post_init__(self):
        """Create directories if they don't exist."""
        for path in [self.projects_dir, self.characters_dir, 
                    self.videos_dir, self.models_dir, self.logs_dir]:
            Path(path).mkdir(parents=True, exist_ok=True)


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    log_file: str = "./logs/ai_video_generator.log"
    max_file_size: int = 10 * 1024 * 1024  # 10MB
    backup_count: int = 5


class Config:
    """Main configuration class."""
    
    def __init__(self, config_file: Optional[str] = None):
        """Initialize configuration from environment and config file."""
        self.model = ModelConfig()
        self.api = APIConfig()
        self.paths = PathConfig()
        self.logging = LoggingConfig()
        
        # Load from environment variables
        self._load_from_env()
        
        # Load from config file if provided
        if config_file and Path(config_file).exists():
            self._load_from_file(config_file)
    
    def _load_from_env(self):
        """Load configuration from environment variables."""
        # API Keys
        self.api.openai_api_key = os.getenv("OPENAI_API_KEY")
        self.api.huggingface_api_key = os.getenv("HUGGINGFACE_API_KEY")
        self.api.runwayml_api_key = os.getenv("RUNWAYML_API_KEY")
        
        # Database
        self.database_url = os.getenv("DATABASE_URL", "sqlite:///ai_video_generator.db")
        
        # Model Configuration
        self.model.video_model = os.getenv("DEFAULT_VIDEO_MODEL", self.model.video_model)
        self.model.image_model = os.getenv("DEFAULT_IMAGE_MODEL", self.model.image_model)
        self.model.face_model = os.getenv("DEFAULT_FACE_MODEL", self.model.face_model)
        
        # Processing Configuration
        self.api.max_concurrent_videos = int(os.getenv("MAX_CONCURRENT_VIDEOS", 
                                                      self.api.max_concurrent_videos))
        self.api.max_concurrent_images = int(os.getenv("MAX_CONCURRENT_IMAGES", 
                                                      self.api.max_concurrent_images))
        self.model.video_quality = os.getenv("VIDEO_QUALITY", self.model.video_quality)
        self.model.image_resolution = int(os.getenv("IMAGE_RESOLUTION", 
                                                   self.model.image_resolution))
        
        # File Paths
        self.paths.projects_dir = os.getenv("PROJECTS_DIR", self.paths.projects_dir)
        self.paths.characters_dir = os.getenv("CHARACTERS_DIR", self.paths.characters_dir)
        self.paths.videos_dir = os.getenv("VIDEOS_DIR", self.paths.videos_dir)
        self.paths.models_dir = os.getenv("MODELS_DIR", self.paths.models_dir)
        
        # Logging
        self.logging.level = os.getenv("LOG_LEVEL", self.logging.level)
        self.logging.log_file = os.getenv("LOG_FILE", self.logging.log_file)
    
    def _load_from_file(self, config_file: str):
        """Load configuration from YAML file."""
        try:
            with open(config_file, 'r') as f:
                config_data = yaml.safe_load(f)
            
            # Update configuration with file data
            if 'model' in config_data:
                for key, value in config_data['model'].items():
                    if hasattr(self.model, key):
                        setattr(self.model, key, value)
            
            if 'api' in config_data:
                for key, value in config_data['api'].items():
                    if hasattr(self.api, key):
                        setattr(self.api, key, value)
            
            if 'paths' in config_data:
                for key, value in config_data['paths'].items():
                    if hasattr(self.paths, key):
                        setattr(self.paths, key, value)
            
            if 'logging' in config_data:
                for key, value in config_data['logging'].items():
                    if hasattr(self.logging, key):
                        setattr(self.logging, key, value)
                        
        except Exception as e:
            print(f"Warning: Could not load config file {config_file}: {e}")
    
    def save_to_file(self, config_file: str):
        """Save current configuration to YAML file."""
        config_data = {
            'model': {
                'video_model': self.model.video_model,
                'image_model': self.model.image_model,
                'face_model': self.model.face_model,
                'nlp_model': self.model.nlp_model,
                'image_resolution': self.model.image_resolution,
                'video_quality': self.model.video_quality,
                'max_frames': self.model.max_frames,
                'fps': self.model.fps
            },
            'api': {
                'max_concurrent_videos': self.api.max_concurrent_videos,
                'max_concurrent_images': self.api.max_concurrent_images,
                'request_timeout': self.api.request_timeout
            },
            'paths': {
                'projects_dir': self.paths.projects_dir,
                'characters_dir': self.paths.characters_dir,
                'videos_dir': self.paths.videos_dir,
                'models_dir': self.paths.models_dir,
                'logs_dir': self.paths.logs_dir
            },
            'logging': {
                'level': self.logging.level,
                'log_file': self.logging.log_file,
                'max_file_size': self.logging.max_file_size,
                'backup_count': self.logging.backup_count
            }
        }
        
        with open(config_file, 'w') as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        errors = []
        
        # Check required API keys based on selected models
        if self.model.video_model in ["sora", "openai"] and not self.api.openai_api_key:
            errors.append("OpenAI API key required for Sora video generation")
        
        if self.model.image_model.startswith("stabilityai") and not self.api.huggingface_api_key:
            errors.append("HuggingFace API key recommended for Stability AI models")
        
        # Check directory permissions
        for path in [self.paths.projects_dir, self.paths.characters_dir, 
                    self.paths.videos_dir, self.paths.models_dir]:
            if not os.access(path, os.W_OK):
                errors.append(f"Cannot write to directory: {path}")
        
        if errors:
            print("Configuration validation errors:")
            for error in errors:
                print(f"  - {error}")
            return False
        
        return True
    
    def get_character_reference_path(self, character_id: str) -> str:
        """Get path for character reference images."""
        return os.path.join(self.paths.characters_dir, f"character_{character_id}")
    
    def get_project_path(self, project_id: str) -> str:
        """Get path for project files."""
        return os.path.join(self.paths.projects_dir, f"project_{project_id}")
    
    def get_video_path(self, video_id: str) -> str:
        """Get path for generated videos."""
        return os.path.join(self.paths.videos_dir, f"video_{video_id}")
    
    def reload(self):
        """Reload configuration from environment and files."""
        self._load_from_env()
        logger.info("Configuration reloaded from environment variables")


# Global configuration instance
config = Config()
