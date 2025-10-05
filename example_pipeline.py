#!/usr/bin/env python3
"""
Example Pipeline Script for AI Video Generation System.
Demonstrates the complete workflow from script to video.
"""

import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from src.main import AIVideoGeneratorApp
from src.database import db_manager

def main():
    """Run a complete example pipeline."""
    print("AI Video Generation System - Example Pipeline")
    print("=" * 50)
    
    # Create a sample script
    sample_script = """
FADE IN:

INT. LIVING ROOM - DAY

JOHN, a confident businessman in his 40s, sits on the couch reading a newspaper.

JOHN
(confident)
I'm sure this deal will work out perfectly.

MARY enters the room, looking nervous.

MARY
(worried)
I'm not so sure about this, John. What if something goes wrong?

JOHN
Don't worry, Mary. I've handled worse situations before.

CUT TO:

EXT. OFFICE BUILDING - NIGHT

The building stands tall against the night sky.
"""
    
    # Save sample script
    script_path = Path("sample_script.txt")
    with open(script_path, "w") as f:
        f.write(sample_script)
    
    try:
        # Create project
        print("1. Creating project...")
        project_id = db_manager.create_project("Sample Project", str(script_path))
        print(f"   Project created with ID: {project_id}")
        
        # Initialize the app
        print("2. Initializing AI Video Generator...")
        app = AIVideoGeneratorApp()
        
        # Extract characters
        print("3. Extracting characters from script...")
        app.extract_characters(project_id)
        characters = db_manager.get_project_characters(project_id)
        print(f"   Extracted {len(characters)} characters:")
        for char in characters:
            print(f"   - {char.name}: {char.description}")
        
        # Generate character references
        print("4. Generating character references...")
        app.generate_character_references(project_id)
        print("   Character references generated")
        
        # Generate video (this would normally require storyboard)
        print("5. Generating video...")
        app.generate_video(project_id)
        print("   Video generation completed")
        
        # Get final status
        summary = db_manager.get_project_summary(project_id)
        print(f"\nFinal Status:")
        print(f"   Project: {summary['project'].name}")
        print(f"   Characters: {summary['character_count']}")
        print(f"   Videos: {summary['video_count']}")
        
        print("\nPipeline completed successfully!")
        
    except Exception as e:
        print(f"Error: {e}")
        return 1
    
    finally:
        # Clean up
        if script_path.exists():
            script_path.unlink()
        print("Cleanup completed")
    
    return 0

if __name__ == "__main__":
    sys.exit(main())
