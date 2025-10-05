from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path
import shutil
import time
import threading
from typing import Dict, Any, List

from .config import config
from .database import db_manager
from .main import AIVideoGeneratorApp

app = FastAPI(title="AI Video Generator API")

# Allow CORS from frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static folders so frontend can fetch generated files
app.mount("/static/projects", StaticFiles(directory=config.paths.projects_dir), name="projects")
app.mount("/static/characters", StaticFiles(directory=config.paths.characters_dir), name="characters")
app.mount("/static/videos", StaticFiles(directory=config.paths.videos_dir), name="videos")


def _simulate_pipeline(project_id: int):
    """Simple simulation of pipeline stages. Kept for backward compatibility."""
    try:
        stages = [
            ("characters_extracted", 1.0),
            ("references_generated", 1.5),
            ("storyboard_analyzed", 1.0),
            ("videos_generated", 2.0),
        ]

        db_manager.update_project_status(project_id, "processing")
        for status, delay in stages:
            time.sleep(delay)
            db_manager.update_project_status(project_id, status)

        db_manager.update_project_status(project_id, "completed")
    except Exception as e:
        db_manager.update_project_status(project_id, "failed")


def _run_real_pipeline(project_id: int, storyboard_path: str = None):
    """Run the real pipeline using AIVideoGeneratorApp; called in a background thread."""
    try:
        app = AIVideoGeneratorApp()
        db_manager.update_project_status(project_id, "processing")

        # 1) Extract characters from script
        try:
            app.extract_characters(project_id)
            db_manager.update_project_status(project_id, "characters_extracted")
        except Exception as e:
            db_manager.update_project_status(project_id, "failed")
            return

        # 2) Generate character references
        try:
            app.generate_character_references(project_id)
            db_manager.update_project_status(project_id, "references_generated")
        except Exception as e:
            db_manager.update_project_status(project_id, "failed")
            return

        # 3) Analyze storyboard (optional)
        if storyboard_path:
            try:
                app.analyze_storyboard(project_id, storyboard_path)
                db_manager.update_project_status(project_id, "storyboard_analyzed")
            except Exception as e:
                db_manager.update_project_status(project_id, "failed")
                return

        # 4) Generate videos
        try:
            app.generate_video(project_id)
            db_manager.update_project_status(project_id, "videos_generated")
        except Exception as e:
            db_manager.update_project_status(project_id, "failed")
            return

        db_manager.update_project_status(project_id, "completed")
    except Exception as e:
        db_manager.update_project_status(project_id, "failed")


@app.post("/api/projects")
async def create_project(
    name: str = Form(...), 
    script: UploadFile = File(...), 
    storyboards: List[UploadFile] = File(None)
) -> Dict[str, Any]:
    """Create a project by uploading the script file. Supports TXT and PDF files. Returns the project id and status."""
    # Validate file type
    script_extension = Path(script.filename).suffix.lower()
    if script_extension not in ['.txt', '.pdf']:
        raise HTTPException(status_code=400, detail="Script file must be .txt or .pdf format")
    
    # Save uploaded script temporarily then create project
    projects_root = Path(config.paths.projects_dir)
    projects_root.mkdir(parents=True, exist_ok=True)

    # Use a temp path first
    tmp_dir = projects_root / "_tmp_uploads"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    script_path = tmp_dir / script.filename
    with script_path.open("wb") as f:
        shutil.copyfileobj(script.file, f)

    # Create project record pointing at the saved script
    project_id = db_manager.create_project(name, str(script_path))

    # Move script into project folder
    project_dir = Path(config.get_project_path(str(project_id)))
    project_dir.mkdir(parents=True, exist_ok=True)
    final_script_path = project_dir / script.filename
    shutil.move(str(script_path), final_script_path)

    # Update project record to point to final script
    db_manager.update_project_script_path(project_id, str(final_script_path))
    db_manager.update_project_status(project_id, "created")

    storyboard_paths = []
    if storyboards:
        for i, storyboard in enumerate(storyboards):
            # Validate storyboard file type
            storyboard_extension = Path(storyboard.filename).suffix.lower()
            if storyboard_extension not in ['.jpg', '.jpeg', '.png', '.gif', '.bmp']:
                raise HTTPException(status_code=400, detail=f"Storyboard file {storyboard.filename} must be an image format (.jpg, .png, etc.)")
            
            storyboard_tmp = tmp_dir / f"{i}_{storyboard.filename}"
            with storyboard_tmp.open("wb") as f:
                shutil.copyfileobj(storyboard.file, f)

            storyboard_final_path = project_dir / f"{i}_{storyboard.filename}"
            shutil.move(str(storyboard_tmp), storyboard_final_path)
            storyboard_paths.append(str(storyboard_final_path))

        # Optionally attach storyboard paths to project config
        db_manager.update_project_config(project_id, {"storyboard_paths": storyboard_paths})

    return {
        "project_id": project_id, 
        "status": "created", 
        "script_type": script_extension,
        "storyboards": storyboard_paths
    }


@app.post("/api/projects/{project_id}/run")
async def run_project(project_id: int, background_tasks: BackgroundTasks, use_simulation: bool = Form(False)):
    """Trigger pipeline run for a project. Runs in background (simulated by default)."""
    project = db_manager.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    # Determine storyboard path if present
    project = db_manager.get_project(project_id)
    storyboard_path = None
    if project and project.config and isinstance(project.config, dict):
        storyboard_path = project.config.get('storyboard_path')

    # Run pipeline in separate thread via background tasks
    thread = None
    if use_simulation:
        thread = threading.Thread(target=_simulate_pipeline, args=(project_id,))
    else:
        thread = threading.Thread(target=_run_real_pipeline, args=(project_id, storyboard_path))

    thread.start()

    return {"project_id": project_id, "status": "processing"}


def _serialize_project_summary(summary) -> Dict[str, Any]:
    # summary may contain ORM objects; convert to primitives
    if not summary:
        return {}

    def _to_dict(obj):
        if hasattr(obj, '__dict__'):
            d = {}
            for k, v in obj.__dict__.items():
                if k.startswith('_'):
                    continue
                try:
                    if isinstance(v, (int, str, float, list, dict, type(None))):
                        d[k] = v
                    else:
                        d[k] = str(v)
                except Exception:
                    d[k] = str(v)
            return d
        return str(obj)

    return {
        'project': _to_dict(summary.get('project')),
        'character_count': summary.get('character_count'),
        'scene_count': summary.get('scene_count'),
        'video_count': summary.get('video_count'),
        'completed_videos': summary.get('completed_videos'),
    }


@app.get("/api/projects/{project_id}/status")
async def project_status(project_id: int):
    summary = db_manager.get_project_summary(project_id)
    if not summary:
        raise HTTPException(status_code=404, detail="Project not found")

    data = _serialize_project_summary(summary)

    # Attempt to list video files for the project
    videos = db_manager.get_project_videos(project_id)
    video_files = []
    for v in videos:
        try:
            video_files.append({
                'id': v.id,
                'path': v.video_path,
                'status': v.status
            })
        except Exception:
            continue

    data['videos'] = video_files

    return data


@app.get("/api/projects")
async def list_projects():
    projects = db_manager.list_projects()
    return [{"id": p.id, "name": p.name, "status": p.status, "created_at": str(p.created_at)} for p in projects]


@app.get("/api/projects/{project_id}")
async def get_project(project_id: int):
    """Get detailed project information."""
    project = db_manager.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    return {
        "id": project.id,
        "name": project.name,
        "status": project.status,
        "script_path": project.script_path,
        "config": project.config,
        "created_at": str(project.created_at),
        "updated_at": str(project.updated_at)
    }


@app.get("/api/projects/{project_id}/characters")
async def get_project_characters(project_id: int):
    """Get all characters for a project."""
    characters = db_manager.get_project_characters(project_id)
    return [
        {
            "id": char.id,
            "name": char.name,
            "description": char.description,
            "traits": char.traits,
            "importance_score": char.importance_score,
            "dialogue_count": char.dialogue_count
        }
        for char in characters
    ]


@app.get("/api/projects/{project_id}/scenes")
async def get_project_scenes(project_id: int):
    """Get all scenes for a project."""
    # This would need to be implemented in the database manager
    # For now, return empty list
    return []


@app.delete("/api/projects/{project_id}")
async def delete_project(project_id: int):
    """Delete a project and all its associated data."""
    project = db_manager.get_project(project_id)
    if not project:
        raise HTTPException(status_code=404, detail="Project not found")
    
    # Clean up project files and database records
    db_manager.cleanup_project(project_id)
    
    return {"message": f"Project {project_id} deleted successfully"}


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": time.time(),
        "version": "1.0.0"
    }


@app.get("/api/config")
async def get_config():
    """Get current system configuration."""
    return {
        "model": {
            "video_model": config.model.video_model,
            "image_model": config.model.image_model,
            "face_model": config.model.face_model,
            "nlp_model": config.model.nlp_model,
            "image_resolution": config.model.image_resolution,
            "video_quality": config.model.video_quality,
            "max_frames": config.model.max_frames,
            "fps": config.model.fps
        },
        "api": {
            "max_concurrent_videos": config.api.max_concurrent_videos,
            "max_concurrent_images": config.api.max_concurrent_images,
            "request_timeout": config.api.request_timeout
        },
        "paths": {
            "projects_dir": config.paths.projects_dir,
            "characters_dir": config.paths.characters_dir,
            "videos_dir": config.paths.videos_dir,
            "models_dir": config.paths.models_dir
        }
    }
