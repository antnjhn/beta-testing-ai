"""
Database management for AI Video Generation System.
Handles character, scene, video, and project data persistence.
"""

import os
from datetime import datetime
from typing import List, Dict, Any, Optional
from sqlalchemy import create_engine, Column, Integer, String, Text, DateTime, Float, Boolean, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session
from sqlalchemy.dialects.sqlite import JSON
from .config import config

Base = declarative_base()


class Project(Base):
    """Project table for managing video generation projects."""
    __tablename__ = 'projects'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(255), nullable=False)
    script_path = Column(String(500), nullable=False)
    status = Column(String(50), default='created')  # created, processing, completed, failed
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    config = Column(JSON)  # Store project-specific configuration
    
    # Relationships
    characters = relationship("Character", back_populates="project", cascade="all, delete-orphan")
    scenes = relationship("Scene", back_populates="project", cascade="all, delete-orphan")
    videos = relationship("Video", back_populates="project", cascade="all, delete-orphan")


class Character(Base):
    """Character table for storing character information and references."""
    __tablename__ = 'characters'
    
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey('projects.id'), nullable=False)
    name = Column(String(255), nullable=False)
    description = Column(Text)
    traits = Column(JSON)  # Physical and personality traits
    importance_score = Column(Float, default=0.0)  # Based on dialogue frequency
    reference_images = Column(JSON)  # Paths to reference images
    face_embeddings = Column(JSON)  # Face recognition embeddings
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    project = relationship("Project", back_populates="characters")
    scene_characters = relationship("SceneCharacter", back_populates="character")


class Scene(Base):
    """Scene table for storing scene information from scripts and storyboards."""
    __tablename__ = 'scenes'
    
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey('projects.id'), nullable=False)
    scene_number = Column(Integer, nullable=False)
    header = Column(String(500))  # Scene header (INT./EXT. etc.)
    description = Column(Text)
    dialogue = Column(Text)
    action = Column(Text)
    camera_notes = Column(Text)
    emotions = Column(JSON)  # Detected emotions
    characters_present = Column(JSON)  # Character IDs present in scene
    storyboard_path = Column(String(500))
    storyboard_analysis = Column(JSON)  # Analysis results
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    
    # Relationships
    project = relationship("Project", back_populates="scenes")
    scene_characters = relationship("SceneCharacter", back_populates="scene")
    videos = relationship("Video", back_populates="scene")


class SceneCharacter(Base):
    """Junction table for scene-character relationships."""
    __tablename__ = 'scene_characters'
    
    id = Column(Integer, primary_key=True)
    scene_id = Column(Integer, ForeignKey('scenes.id'), nullable=False)
    character_id = Column(Integer, ForeignKey('characters.id'), nullable=False)
    confidence_score = Column(Float, default=0.0)  # Character identification confidence
    is_primary = Column(Boolean, default=False)  # Primary character in scene
    
    # Relationships
    scene = relationship("Scene", back_populates="scene_characters")
    character = relationship("Character", back_populates="scene_characters")


class Video(Base):
    """Video table for storing generated video information."""
    __tablename__ = 'videos'
    
    id = Column(Integer, primary_key=True)
    project_id = Column(Integer, ForeignKey('projects.id'), nullable=False)
    scene_id = Column(Integer, ForeignKey('scenes.id'), nullable=True)
    video_path = Column(String(500), nullable=False)
    generation_params = Column(JSON)  # Parameters used for generation
    quality_score = Column(Float)  # AI-assessed quality score
    duration = Column(Float)  # Video duration in seconds
    resolution = Column(String(50))  # Video resolution
    fps = Column(Integer)  # Frames per second
    status = Column(String(50), default='generating')  # generating, completed, failed
    error_message = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
    completed_at = Column(DateTime)
    
    # Relationships
    project = relationship("Project", back_populates="videos")
    scene = relationship("Scene", back_populates="videos")


class DatabaseManager:
    """Database manager for handling all database operations."""
    
    def __init__(self, database_url: str = None):
        """Initialize database connection."""
        self.database_url = database_url or config.database_url
        self.engine = create_engine(self.database_url, echo=False)
        self.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.engine)
        
        # Create tables
        Base.metadata.create_all(bind=self.engine)
    
    def get_session(self) -> Session:
        """Get database session."""
        return self.SessionLocal()
    
    # Project operations
    def create_project(self, name: str, script_path: str, config_data: Dict = None) -> int:
        """Create a new project."""
        with self.get_session() as session:
            project = Project(
                name=name,
                script_path=script_path,
                config=config_data or {}
            )
            session.add(project)
            session.commit()
            return project.id
    
    def get_project(self, project_id: int) -> Optional[Project]:
        """Get project by ID."""
        with self.get_session() as session:
            return session.query(Project).filter(Project.id == project_id).first()
    
    def update_project_status(self, project_id: int, status: str):
        """Update project status."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if project:
                project.status = status
                project.updated_at = datetime.utcnow()
                session.commit()

    def update_project_script_path(self, project_id: int, script_path: str):
        """Update the stored script path for a project."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if project:
                project.script_path = script_path
                project.updated_at = datetime.utcnow()
                session.commit()

    def update_project_config(self, project_id: int, config_data: Dict):
        """Update the project's config JSON (merge with existing)."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if project:
                current = project.config or {}
                current.update(config_data or {})
                project.config = current
                project.updated_at = datetime.utcnow()
                session.commit()
    
    def list_projects(self) -> List[Project]:
        """List all projects."""
        with self.get_session() as session:
            return session.query(Project).order_by(Project.created_at.desc()).all()
    
    # Character operations
    def create_character(self, project_id: int, name: str, description: str = None, 
                        traits: Dict = None, importance_score: float = 0.0) -> int:
        """Create a new character."""
        with self.get_session() as session:
            character = Character(
                project_id=project_id,
                name=name,
                description=description,
                traits=traits or {},
                importance_score=importance_score
            )
            session.add(character)
            session.commit()
            return character.id
    
    def get_character(self, character_id: int) -> Optional[Character]:
        """Get character by ID."""
        with self.get_session() as session:
            return session.query(Character).filter(Character.id == character_id).first()
    
    def get_project_characters(self, project_id: int) -> List[Character]:
        """Get all characters for a project."""
        with self.get_session() as session:
            return session.query(Character).filter(Character.project_id == project_id).all()
    
    def update_character_references(self, character_id: int, reference_images: List[str]):
        """Update character reference images."""
        with self.get_session() as session:
            character = session.query(Character).filter(Character.id == character_id).first()
            if character:
                character.reference_images = reference_images
                character.updated_at = datetime.utcnow()
                session.commit()
    
    def update_character_embeddings(self, character_id: int, embeddings: List[float]):
        """Update character face embeddings."""
        with self.get_session() as session:
            character = session.query(Character).filter(Character.id == character_id).first()
            if character:
                character.face_embeddings = embeddings
                character.updated_at = datetime.utcnow()
                session.commit()
    
    # Scene operations
    def create_scene(self, project_id: int, scene_number: int, header: str = None,
                    description: str = None, dialogue: str = None, action: str = None,
                    camera_notes: str = None, emotions: List[str] = None) -> int:
        """Create a new scene."""
        with self.get_session() as session:
            scene = Scene(
                project_id=project_id,
                scene_number=scene_number,
                header=header,
                description=description,
                dialogue=dialogue,
                action=action,
                camera_notes=camera_notes,
                emotions=emotions or []
            )
            session.add(scene)
            session.commit()
            return scene.id
    
    def get_scene(self, scene_id: int) -> Optional[Scene]:
        """Get scene by ID."""
        with self.get_session() as session:
            return session.query(Scene).filter(Scene.id == scene_id).first()
    
    def get_project_scenes(self, project_id: int) -> List[Scene]:
        """Get all scenes for a project."""
        with self.get_session() as session:
            return session.query(Scene).filter(Scene.project_id == project_id).order_by(Scene.scene_number).all()
    
    def update_scene_storyboard(self, scene_id: int, storyboard_path: str, analysis: Dict = None):
        """Update scene with storyboard information."""
        with self.get_session() as session:
            scene = session.query(Scene).filter(Scene.id == scene_id).first()
            if scene:
                scene.storyboard_path = storyboard_path
                scene.storyboard_analysis = analysis
                scene.updated_at = datetime.utcnow()
                session.commit()
    
    def add_scene_character(self, scene_id: int, character_id: int, 
                           confidence_score: float = 0.0, is_primary: bool = False):
        """Add character to scene."""
        with self.get_session() as session:
            scene_character = SceneCharacter(
                scene_id=scene_id,
                character_id=character_id,
                confidence_score=confidence_score,
                is_primary=is_primary
            )
            session.add(scene_character)
            session.commit()
    
    # Video operations
    def create_video(self, project_id: int, video_path: str, generation_params: Dict = None,
                    scene_id: int = None) -> int:
        """Create a new video record."""
        with self.get_session() as session:
            video = Video(
                project_id=project_id,
                scene_id=scene_id,
                video_path=video_path,
                generation_params=generation_params or {}
            )
            session.add(video)
            session.commit()
            return video.id
    
    def get_video(self, video_id: int) -> Optional[Video]:
        """Get video by ID."""
        with self.get_session() as session:
            return session.query(Video).filter(Video.id == video_id).first()
    
    def get_project_videos(self, project_id: int) -> List[Video]:
        """Get all videos for a project."""
        with self.get_session() as session:
            return session.query(Video).filter(Video.project_id == project_id).all()
    
    def update_video_status(self, video_id: int, status: str, quality_score: float = None,
                           error_message: str = None):
        """Update video status and metadata."""
        with self.get_session() as session:
            video = session.query(Video).filter(Video.id == video_id).first()
            if video:
                video.status = status
                if quality_score is not None:
                    video.quality_score = quality_score
                if error_message:
                    video.error_message = error_message
                if status == 'completed':
                    video.completed_at = datetime.utcnow()
                session.commit()
    
    def get_scene_videos(self, scene_id: int) -> List[Video]:
        """Get all videos for a scene."""
        with self.get_session() as session:
            return session.query(Video).filter(Video.scene_id == scene_id).all()
    
    # Utility methods
    def get_project_summary(self, project_id: int) -> Dict[str, Any]:
        """Get comprehensive project summary."""
        with self.get_session() as session:
            project = session.query(Project).filter(Project.id == project_id).first()
            if not project:
                return {}
            
            characters = session.query(Character).filter(Character.project_id == project_id).all()
            scenes = session.query(Scene).filter(Scene.project_id == project_id).all()
            videos = session.query(Video).filter(Video.project_id == project_id).all()
            
            return {
                'project': project,
                'character_count': len(characters),
                'scene_count': len(scenes),
                'video_count': len(videos),
                'completed_videos': len([v for v in videos if v.status == 'completed']),
                'characters': characters,
                'scenes': scenes,
                'videos': videos
            }
    
    def cleanup_project(self, project_id: int):
        """Clean up project data and files."""
        with self.get_session() as session:
            # Get project data
            project = session.query(Project).filter(Project.id == project_id).first()
            if not project:
                return
            
            # Delete database records (cascade will handle related records)
            session.delete(project)
            session.commit()
            
            # Clean up files
            project_path = config.get_project_path(str(project_id))
            if os.path.exists(project_path):
                import shutil
                shutil.rmtree(project_path)


# Global database manager instance
db_manager = DatabaseManager()
