"""
AI Video Generation System with Character Consistency

A comprehensive Python-based AI video generation system that processes movie scripts 
and storyboards to generate videos with consistent characters.
"""

__version__ = "1.0.0"
__author__ = "AI Video Generation Team"
__email__ = "contact@aivideogen.com"

from .config import config
from .database import db_manager
from .script_parser import ScriptParser
from .character_generator import CharacterGenerator
# from .storyboard_analyzer import StoryboardAnalyzer  # Commented out to prevent memory issues
from .video_generator import VideoGenerator

__all__ = [
    'config',
    'db_manager', 
    'ScriptParser',
    'CharacterGenerator',
    # 'StoryboardAnalyzer',  # Commented out to prevent memory issues
    'VideoGenerator'
]
