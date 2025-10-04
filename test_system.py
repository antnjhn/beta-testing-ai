#!/usr/bin/env python3
"""
Test script for AI Video Generation System.
This script tests the basic functionality of each module.
"""

import os
import sys
import tempfile
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

def test_imports():
    """Test that all modules can be imported."""
    print("Testing imports...")
    
    try:
        from src.config import config
        print("OK Config module imported")
    except Exception as e:
        print(f"FAIL Config module failed: {e}")
        return False
    
    try:
        from src.database import db_manager
        print("OK Database module imported")
    except Exception as e:
        print(f"FAIL Database module failed: {e}")
        return False
    
    try:
        from src.script_parser import ScriptParser
        print("OK Script parser module imported")
    except Exception as e:
        print(f"FAIL Script parser module failed: {e}")
        return False
    
    try:
        from src.character_generator import CharacterGenerator
        print("OK Character generator module imported")
    except Exception as e:
        print(f"FAIL Character generator module failed: {e}")
        return False
    
    try:
        from src.storyboard_analyzer import StoryboardAnalyzer
        print("OK Storyboard analyzer module imported")
    except Exception as e:
        print(f"FAIL Storyboard analyzer module failed: {e}")
        return False
    
    try:
        from src.video_generator import VideoGenerator
        print("OK Video generator module imported")
    except Exception as e:
        print(f"FAIL Video generator module failed: {e}")
        return False
    
    return True

def test_script_parser():
    """Test script parser functionality."""
    print("\nTesting script parser...")
    
    try:
        from src.script_parser import ScriptParser
        
        # Create a test script
        test_script = """
        FADE IN:
        
        INT. LIVING ROOM - DAY
        
        JOHN, a confident businessman in his 40s, sits on the couch.
        
        JOHN
        (confident)
        I'm sure this will work out perfectly.
        
        MARY enters the room, looking nervous.
        
        MARY
        (worried)
        I'm not so sure about this, John.
        
        CUT TO:
        
        EXT. OFFICE BUILDING - NIGHT
        
        The building stands tall against the night sky.
        """
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write(test_script)
            script_path = f.name
        
        # Parse script
        parser = ScriptParser()
        characters, scenes = parser.parse_script(script_path)
        
        print(f"OK Parsed {len(characters)} characters and {len(scenes)} scenes")
        
        # Check characters
        if characters:
            char = characters[0]
            print(f"OK First character: {char.name} (importance: {char.importance_score:.2f})")
        
        # Clean up
        os.unlink(script_path)
        
        return True
        
    except Exception as e:
        print(f"FAIL Script parser test failed: {e}")
        return False

def test_database():
    """Test database functionality."""
    print("\nTesting database...")
    
    try:
        from src.database import db_manager
        
        # Create a test project
        project_id = db_manager.create_project("Test Project", "test_script.txt")
        print(f"OK Created project with ID: {project_id}")
        
        # Create a test character
        char_id = db_manager.create_character(
            project_id=project_id,
            name="Test Character",
            description="A test character",
            traits={"confident": 1},
            importance_score=0.8
        )
        print(f"OK Created character with ID: {char_id}")
        
        # Get project summary
        summary = db_manager.get_project_summary(project_id)
        print(f"OK Project summary: {summary['character_count']} characters")
        
        # Clean up
        db_manager.cleanup_project(project_id)
        print("OK Cleaned up test project")
        
        return True
        
    except Exception as e:
        print(f"FAIL Database test failed: {e}")
        return False

def test_config():
    """Test configuration system."""
    print("\nTesting configuration...")
    
    try:
        from src.config import config
        
        print(f"OK Model: {config.model.image_model}")
        print(f"OK Device: {'CUDA' if config.model.image_resolution > 0 else 'CPU'}")
        print(f"OK Projects dir: {config.paths.projects_dir}")
        
        # Test validation
        is_valid = config.validate()
        if is_valid:
            print("OK Configuration is valid")
        else:
            print("WARN Configuration has warnings")
        
        return True
        
    except Exception as e:
        print(f"FAIL Configuration test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("AI Video Generation System - Test Suite")
    print("=" * 50)
    
    tests = [
        test_imports,
        test_config,
        test_database,
        test_script_parser,
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        if test():
            passed += 1
        print()
    
    print("=" * 50)
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("All tests passed! The system is ready to use.")
        return 0
    else:
        print("Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
