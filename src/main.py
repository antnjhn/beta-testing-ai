"""
Main Application for AI Video Generation System.
CLI interface for managing video generation projects.
"""

import os
import sys
import json
import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
import click
from loguru import logger
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeElapsedColumn
from rich.table import Table
from rich.panel import Panel

# Add src directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from .config import config
from .database import db_manager
from .script_parser import ScriptParser
from .character_generator import CharacterGenerator
from .storyboard_analyzer import StoryboardAnalyzer
from .video_generator import VideoGenerator

console = Console()


class AIVideoGeneratorApp:
    """Main application class for AI Video Generation System."""
    
    def __init__(self):
        """Initialize the application."""
        self.script_parser = ScriptParser()
        self.character_generator = CharacterGenerator()
        self.storyboard_analyzer = StoryboardAnalyzer()
        self.video_generator = VideoGenerator()
        
        # Load models
        self._load_models()
    
    def _load_models(self):
        """Load all required models."""
        try:
            console.print("[bold blue]Loading AI models...[/bold blue]")
            
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                console=console
            ) as progress:
                # Load script parser
                task1 = progress.add_task("Loading NLP models...", total=None)
                # Script parser loads models in __init__
                progress.update(task1, completed=True)
                
                # Load character generator
                task2 = progress.add_task("Loading image generation models...", total=None)
                self.character_generator.load_models()
                progress.update(task2, completed=True)
                
                # Load storyboard analyzer
                task3 = progress.add_task("Loading computer vision models...", total=None)
                # Storyboard analyzer loads models in __init__
                progress.update(task3, completed=True)
                
                # Load video generator
                task4 = progress.add_task("Loading video generation models...", total=None)
                self.video_generator.load_models()
                progress.update(task4, completed=True)
            
            console.print("[bold green]All models loaded successfully![/bold green]")
            
        except Exception as e:
            console.print(f"[bold red]Failed to load models: {e}[/bold red]")
            raise
    
    def create_project(self, name: str, script_path: str) -> int:
        """Create a new video generation project."""
        console.print(f"[bold blue]Creating project: {name}[/bold blue]")
        
        if not os.path.exists(script_path):
            raise FileNotFoundError(f"Script file not found: {script_path}")
        
        # Create project in database
        project_id = db_manager.create_project(name, script_path)
        
        # Create project directory
        project_dir = config.get_project_path(str(project_id))
        os.makedirs(project_dir, exist_ok=True)
        
        console.print(f"[bold green]Project created with ID: {project_id}[/bold green]")
        return project_id
    
    def extract_characters(self, project_id: int) -> List[Dict[str, Any]]:
        """Extract characters from script."""
        console.print(f"[bold blue]Extracting characters from project {project_id}...[/bold blue]")
        
        # Get project
        project = db_manager.get_project(project_id)
        if not project:
            raise ValueError(f"Project {project_id} not found")
        
        # Parse script
        characters, scenes = self.script_parser.parse_script(project.script_path)
        
        # Save characters to database
        character_data = []
        for char in characters:
            char_id = db_manager.create_character(
                project_id=project_id,
                name=char.name,
                description=char.description,
                traits=char.traits,
                importance_score=char.importance_score
            )
            
            character_data.append({
                'id': str(char_id),
                'name': char.name,
                'description': char.description,
                'traits': char.traits,
                'importance_score': char.importance_score
            })
        
        # Save scenes to database
        for scene in scenes:
            scene_id = db_manager.create_scene(
                project_id=project_id,
                scene_number=scene.scene_number,
                header=scene.header,
                description=scene.description,
                dialogue=json.dumps(scene.dialogue),
                action=json.dumps(scene.action),
                camera_notes=json.dumps(scene.camera_notes),
                emotions=scene.emotions
            )
        
        # Update project status
        db_manager.update_project_status(project_id, "characters_extracted")
        
        console.print(f"[bold green]Extracted {len(characters)} characters and {len(scenes)} scenes[/bold green]")
        return character_data
    
    def generate_character_references(self, project_id: int, character_ids: List[int] = None) -> List[Dict[str, Any]]:
        """Generate character reference images."""
        console.print(f"[bold blue]Generating character references for project {project_id}...[/bold blue]")
        
        # Get characters
        if character_ids:
            characters = [db_manager.get_character(cid) for cid in character_ids]
            characters = [c for c in characters if c]  # Filter out None values
        else:
            characters = db_manager.get_project_characters(project_id)
        
        if not characters:
            raise ValueError("No characters found for project")
        
        # Prepare character data
        character_data = []
        for char in characters:
            character_data.append({
                'id': str(char.id),
                'name': char.name,
                'description': char.description,
                'traits': char.traits or {}
            })
        
        # Generate references
        output_dir = config.get_character_reference_path("")
        references = self.character_generator.batch_generate_characters(character_data, output_dir)
        
        # Update character records with reference images
        for ref in references:
            char_id = int(ref.character_id)
            reference_paths = [view.image_path for view in ref.views]
            db_manager.update_character_references(char_id, reference_paths)
            
            # Update face embeddings
            if ref.face_embeddings:
                db_manager.update_character_embeddings(char_id, ref.face_embeddings)
        
        # Update project status
        db_manager.update_project_status(project_id, "references_generated")
        
        console.print(f"[bold green]Generated references for {len(references)} characters[/bold green]")
        return [{'character_id': ref.character_id, 'name': ref.name, 'views': len(ref.views)} for ref in references]
    
    def analyze_storyboard(self, project_id: int, storyboard_path: str) -> Dict[str, Any]:
        """Analyze storyboard for character identification."""
        console.print(f"[bold blue]Analyzing storyboard for project {project_id}...[/bold blue]")
        
        # Get project characters
        characters = db_manager.get_project_characters(project_id)
        character_data = []
        for char in characters:
            character_data.append({
                'id': str(char.id),
                'name': char.name,
                'reference_images': char.reference_images or [],
                'face_embeddings': char.face_embeddings or []
            })
        
        # Load character database
        self.storyboard_analyzer.load_character_database(character_data)
        
        # Analyze storyboard
        frames = self.storyboard_analyzer.analyze_storyboard(storyboard_path)
        
        # Identify characters
        character_matches = self.storyboard_analyzer.identify_characters_in_scene(frames)
        
        # Update scenes with storyboard information
        for i, frame in enumerate(frames):
            scene = db_manager.get_project_scenes(project_id)[i] if i < len(db_manager.get_project_scenes(project_id)) else None
            if scene:
                # Update scene with storyboard data
                frame_matches = [match for match in character_matches if match.face_id in [f.face_id for f in frame.detected_faces]]
                scene_characters = [match.character_id for match in frame_matches]
                
                # Add scene-character relationships
                for match in frame_matches:
                    db_manager.add_scene_character(
                        scene_id=scene.id,
                        character_id=int(match.character_id),
                        confidence_score=match.confidence,
                        is_primary=match.confidence > 0.8
                    )
        
        # Update project status
        db_manager.update_project_status(project_id, "storyboard_analyzed")
        
        console.print(f"[bold green]Analyzed {len(frames)} frames, identified {len(character_matches)} character matches[/bold green]")
        
        return {
            'frames_analyzed': len(frames),
            'character_matches': len(character_matches),
            'frames': [{'frame_id': f.frame_id, 'characters': f.characters_present} for f in frames]
        }
    
    def generate_video(self, project_id: int, scene_id: int = None) -> Dict[str, Any]:
        """Generate video for project or specific scene."""
        console.print(f"[bold blue]Generating video for project {project_id}...[/bold blue]")
        
        # Get project data
        project = db_manager.get_project(project_id)
        if not project:
            raise ValueError(f"Project {project_id} not found")
        
        # Get scenes
        if scene_id:
            scenes = [db_manager.get_scene(scene_id)]
        else:
            scenes = db_manager.get_project_scenes(project_id)
        
        if not scenes:
            raise ValueError("No scenes found for project")
        
        # Get character matches
        character_matches = []
        for scene in scenes:
            scene_chars = db_manager.get_scene_videos(scene.id)  # This should be scene_characters
            # For now, create placeholder matches
            character_matches.extend([{
                'scene_id': scene.id,
                'character_id': '1',
                'character_name': 'Character',
                'confidence': 0.8
            }])
        
        # Prepare scene data
        scene_data = []
        for scene in scenes:
            scene_data.append({
                'scene_id': scene.id,
                'scene_number': scene.scene_number,
                'description': scene.description,
                'camera_notes': scene.camera_notes,
                'setting': 'INTERIOR',  # Placeholder
                'time_of_day': 'DAY'    # Placeholder
            })
        
        # Generate videos
        output_dir = config.get_video_path(str(project_id))
        os.makedirs(output_dir, exist_ok=True)
        
        videos = self.video_generator.batch_generate_videos(
            scene_data, character_matches, output_dir
        )
        
        # Save video records
        video_ids = []
        for video in videos:
            video_id = db_manager.create_video(
                project_id=project_id,
                video_path=video.video_path,
                generation_params=video.generation_params.__dict__,
                scene_id=video.generation_params.character_references[0] if video.generation_params.character_references else None
            )
            video_ids.append(video_id)
            
            # Update video status
            db_manager.update_video_status(
                video_id, video.status, video.quality_score, video.error_message
            )
        
        # Update project status
        db_manager.update_project_status(project_id, "videos_generated")
        
        console.print(f"[bold green]Generated {len(videos)} videos[/bold green]")
        
        return {
            'videos_generated': len(videos),
            'video_ids': video_ids,
            'output_directory': output_dir
        }
    
    def get_project_status(self, project_id: int) -> Dict[str, Any]:
        """Get comprehensive project status."""
        summary = db_manager.get_project_summary(project_id)
        return summary


# CLI Commands
@click.group()
@click.option('--verbose', '-v', is_flag=True, help='Enable verbose logging')
def cli(verbose):
    """AI Video Generation System CLI."""
    if verbose:
        logger.add(sys.stderr, level="DEBUG")
    else:
        logger.add(sys.stderr, level="INFO")


@cli.command()
@click.option('--name', '-n', required=True, help='Project name')
@click.option('--script', '-s', required=True, help='Path to script file')
def create_project(name, script):
    """Create a new video generation project."""
    try:
        app = AIVideoGeneratorApp()
        project_id = app.create_project(name, script)
        console.print(f"[bold green]Project created successfully![/bold green]")
        console.print(f"Project ID: {project_id}")
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
@click.option('--project-id', '-p', required=True, type=int, help='Project ID')
def extract_characters(project_id):
    """Extract characters from script."""
    try:
        app = AIVideoGeneratorApp()
        characters = app.extract_characters(project_id)
        
        # Display results
        table = Table(title="Extracted Characters")
        table.add_column("ID", style="cyan")
        table.add_column("Name", style="magenta")
        table.add_column("Importance", style="green")
        table.add_column("Description", style="yellow")
        
        for char in characters:
            table.add_row(
                char['id'],
                char['name'],
                f"{char['importance_score']:.2f}",
                char['description'][:50] + "..." if len(char['description']) > 50 else char['description']
            )
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
@click.option('--project-id', '-p', required=True, type=int, help='Project ID')
@click.option('--characters', '-c', help='Comma-separated character IDs (optional)')
def generate_references(project_id, characters):
    """Generate character reference images."""
    try:
        app = AIVideoGeneratorApp()
        
        character_ids = None
        if characters:
            character_ids = [int(cid.strip()) for cid in characters.split(',')]
        
        references = app.generate_character_references(project_id, character_ids)
        
        console.print(f"[bold green]Generated references for {len(references)} characters[/bold green]")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
@click.option('--project-id', '-p', required=True, type=int, help='Project ID')
@click.option('--storyboard', '-s', required=True, help='Path to storyboard image')
def analyze_storyboard(project_id, storyboard):
    """Analyze storyboard for character identification."""
    try:
        app = AIVideoGeneratorApp()
        results = app.analyze_storyboard(project_id, storyboard)
        
        console.print(f"[bold green]Storyboard analysis completed![/bold green]")
        console.print(f"Frames analyzed: {results['frames_analyzed']}")
        console.print(f"Character matches: {results['character_matches']}")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
@click.option('--project-id', '-p', required=True, type=int, help='Project ID')
@click.option('--scene-id', '-s', type=int, help='Specific scene ID (optional)')
def generate_video(project_id, scene_id):
    """Generate video for project or specific scene."""
    try:
        app = AIVideoGeneratorApp()
        results = app.generate_video(project_id, scene_id)
        
        console.print(f"[bold green]Video generation completed![/bold green]")
        console.print(f"Videos generated: {results['videos_generated']}")
        console.print(f"Output directory: {results['output_directory']}")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
@click.option('--project-id', '-p', required=True, type=int, help='Project ID')
def status(project_id):
    """Get project status."""
    try:
        app = AIVideoGeneratorApp()
        status = app.get_project_status(project_id)
        
        # Display project status
        console.print(Panel(f"[bold]Project: {status['project'].name}[/bold]"))
        console.print(f"Status: {status['project'].status}")
        console.print(f"Characters: {status['character_count']}")
        console.print(f"Scenes: {status['scene_count']}")
        console.print(f"Videos: {status['video_count']} ({status['completed_videos']} completed)")
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


@cli.command()
def list_projects():
    """List all projects."""
    try:
        projects = db_manager.list_projects()
        
        if not projects:
            console.print("[yellow]No projects found[/yellow]")
            return
        
        table = Table(title="Projects")
        table.add_column("ID", style="cyan")
        table.add_column("Name", style="magenta")
        table.add_column("Status", style="green")
        table.add_column("Created", style="yellow")
        
        for project in projects:
            table.add_row(
                str(project.id),
                project.name,
                project.status,
                project.created_at.strftime("%Y-%m-%d %H:%M")
            )
        
        console.print(table)
        
    except Exception as e:
        console.print(f"[bold red]Error: {e}[/bold red]")
        sys.exit(1)


if __name__ == "__main__":
    cli()
