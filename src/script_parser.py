"""
Script Parser Module for AI Video Generation System.
Extracts characters, scenes, and dialogue from screenplay formats.
"""

import re
import os
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from pathlib import Path
import spacy
from spacy.matcher import Matcher
from spacy.tokens import Span
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from loguru import logger
import PyPDF2
import pdfplumber

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('vader_lexicon')
except LookupError:
    nltk.download('vader_lexicon')


@dataclass
class CharacterInfo:
    """Character information extracted from script."""
    name: str
    description: str = ""
    traits: Dict[str, Any] = None
    importance_score: float = 0.0
    dialogue_count: int = 0
    first_appearance: int = 0  # Scene number
    last_appearance: int = 0   # Scene number
    relationships: List[str] = None
    
    def __post_init__(self):
        if self.traits is None:
            self.traits = {}
        if self.relationships is None:
            self.relationships = []


@dataclass
class SceneInfo:
    """Scene information extracted from script."""
    scene_number: int
    header: str
    description: str
    dialogue: List[Dict[str, str]]  # [{"character": "JOHN", "text": "Hello world"}]
    action: List[str]
    camera_notes: List[str]
    emotions: List[str]
    characters_present: List[str]
    setting: str
    time_of_day: str
    location: str


class ScriptParser:
    """Main script parser class for extracting screenplay information."""
    
    def __init__(self, model_name: str = "en_core_web_sm"):
        """Initialize the script parser with NLP models."""
        try:
            self.nlp = spacy.load(model_name)
        except OSError:
            logger.error(f"spaCy model '{model_name}' not found. Please install with: python -m spacy download {model_name}")
            raise
        
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        self.matcher = Matcher(self.nlp.vocab)
        
        # Define patterns for screenplay elements
        self._setup_patterns()
        
        # Character name patterns (uppercase, common names)
        self.character_pattern = re.compile(r'^[A-Z][A-Z\s\.\-\']+$')
        self.dialogue_pattern = re.compile(r'^[A-Z][A-Z\s]+:\s*(.+)$')
        
        # Scene header patterns
        self.scene_header_patterns = [
            r'^(INT\.|EXT\.|INTERIOR|EXTERIOR)',
            r'^(FADE IN|FADE OUT|CUT TO|DISSOLVE TO)',
            r'^(SCENE \d+|ACT \d+)',
            r'^(DAY|NIGHT|MORNING|EVENING|DAWN|DUSK)',
            r'^(CONTINUOUS|LATER|SAME TIME|MOMENTS LATER)'
        ]
    
    def _setup_patterns(self):
        """Setup spaCy matcher patterns for screenplay elements."""
        # Character name patterns
        character_pattern = [{"TEXT": {"REGEX": r"^[A-Z][A-Z\s]+$"}}]
        self.matcher.add("CHARACTER", [character_pattern])
        
        # Camera direction patterns
        camera_patterns = [
            [{"LOWER": {"IN": ["close", "close-up", "cu"]}}],
            [{"LOWER": {"IN": ["wide", "wide-shot", "ws"]}}],
            [{"LOWER": {"IN": ["medium", "medium-shot", "ms"]}}],
            [{"LOWER": {"IN": ["over", "over-the-shoulder", "ots"]}}],
            [{"LOWER": {"IN": ["pov", "point", "of", "view"]}}],
            [{"LOWER": {"IN": ["tracking", "track", "dolly"]}}],
            [{"LOWER": {"IN": ["pan", "tilt", "zoom"]}}]
        ]
        self.matcher.add("CAMERA", camera_patterns)
        
        # Action patterns (parentheticals)
        action_pattern = [{"TEXT": "("}, {"TEXT": {"REGEX": r".+"}}, {"TEXT": ")"}]
        self.matcher.add("ACTION", [action_pattern])
    
    def parse_script(self, script_path: str) -> Tuple[List[CharacterInfo], List[SceneInfo]]:
        """Parse script file and extract characters and scenes."""
        logger.info(f"Parsing script: {script_path}")
        
        # Read script file
        script_text = self._read_script_file(script_path)
        if not script_text:
            raise ValueError(f"Could not read script file: {script_path}")
        
        # Extract scenes
        scenes = self._extract_scenes(script_text)
        logger.info(f"Extracted {len(scenes)} scenes")
        
        # Extract characters
        characters = self._extract_characters(scenes)
        logger.info(f"Extracted {len(characters)} characters")
        
        # Rank characters by importance
        characters = self._rank_characters(characters, scenes)
        
        return characters, scenes
    
    def _read_script_file(self, script_path: str) -> str:
        """Read script file and return content. Supports TXT and PDF files."""
        try:
            file_path = Path(script_path)
            file_extension = file_path.suffix.lower()
            
            if file_extension == '.pdf':
                return self._read_pdf_file(script_path)
            else:
                # Default to text file
                with open(script_path, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            logger.error(f"Error reading script file: {e}")
            return ""
    
    def _read_pdf_file(self, pdf_path: str) -> str:
        """Extract text from PDF file using multiple methods for better accuracy."""
        text_content = ""
        
        # Method 1: Try pdfplumber (better for complex layouts)
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text_content += page_text + "\n"
                logger.info(f"Successfully extracted text from PDF using pdfplumber: {pdf_path}")
                return text_content
        except Exception as e:
            logger.warning(f"pdfplumber failed for {pdf_path}: {e}")
        
        # Method 2: Fallback to PyPDF2
        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    text_content += page.extract_text() + "\n"
                logger.info(f"Successfully extracted text from PDF using PyPDF2: {pdf_path}")
                return text_content
        except Exception as e:
            logger.error(f"PyPDF2 also failed for {pdf_path}: {e}")
            return ""
    
    def _extract_scenes(self, script_text: str) -> List[SceneInfo]:
        """Extract scenes from script text."""
        scenes = []
        lines = script_text.split('\n')
        current_scene = None
        scene_number = 0
        last_character = None
        
        for line_num, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            
            # Check if this is a scene header
            is_scene_header = any(re.search(pattern, line, re.IGNORECASE) 
                                for pattern in self.scene_header_patterns)
            
            if is_scene_header:
                # Save previous scene
                if current_scene:
                    scenes.append(current_scene)
                
                # Start new scene
                scene_number += 1
                current_scene = SceneInfo(
                    scene_number=scene_number,
                    header=line,
                    description="",
                    dialogue=[],
                    action=[],
                    camera_notes=[],
                    emotions=[],
                    characters_present=[],
                    setting="",
                    time_of_day="",
                    location=""
                )
                last_character = None
                
                # Extract setting and time from header
                self._extract_scene_metadata(current_scene, line)
            
            elif current_scene:
                # Process scene content with character tracking
                last_character = self._process_scene_line(current_scene, line, line_num, last_character)
        
        # Add final scene
        if current_scene:
            scenes.append(current_scene)
        
        return scenes
    
    def _extract_scene_metadata(self, scene: SceneInfo, header: str):
        """Extract setting, time, and location from scene header."""
        header_upper = header.upper()
        
        # Extract time of day
        time_keywords = ['DAY', 'NIGHT', 'MORNING', 'EVENING', 'DAWN', 'DUSK']
        for time_word in time_keywords:
            if time_word in header_upper:
                scene.time_of_day = time_word
                break
        
        # Extract location
        location_keywords = ['ROOM', 'HOUSE', 'STREET', 'OFFICE', 'CAR', 'PARK', 
                           'RESTAURANT', 'HOSPITAL', 'SCHOOL', 'BEDROOM', 'KITCHEN']
        for location in location_keywords:
            if location in header_upper:
                scene.location = location
                break
        
        # Extract setting (INT./EXT.)
        if 'INT.' in header_upper or 'INTERIOR' in header_upper:
            scene.setting = 'INTERIOR'
        elif 'EXT.' in header_upper or 'EXTERIOR' in header_upper:
            scene.setting = 'EXTERIOR'
    
    def _process_scene_line(self, scene: SceneInfo, line: str, line_num: int, last_character: str = None):
        """Process a line within a scene."""
        # Check for character name (uppercase, standalone)
        if self.character_pattern.match(line) and not line.startswith('('):
            # This is a character name - return it for the next line
            return line.strip()
        
        # Check for dialogue (if we have a character from previous line)
        if last_character and line and not line.startswith('(') and not line.startswith('#'):
            # This is dialogue for the last character
            scene.dialogue.append({
                "character": last_character,
                "text": line.strip()
            })
            
            # Add character to scene
            if last_character not in scene.characters_present:
                scene.characters_present.append(last_character)
            
            # Analyze dialogue sentiment
            sentiment = self.sentiment_analyzer.polarity_scores(line.strip())
            if sentiment['compound'] > 0.1:
                scene.emotions.append('positive')
            elif sentiment['compound'] < -0.1:
                scene.emotions.append('negative')
            else:
                scene.emotions.append('neutral')
            
            return None  # Clear the last character after processing dialogue
        
        # Check for action (parentheticals)
        if line.startswith('(') and line.endswith(')'):
            action_text = line[1:-1].strip()
            scene.action.append(action_text)
            
            # Extract emotions from action
            emotion_keywords = ['angry', 'sad', 'happy', 'fearful', 'surprised', 
                              'disgusted', 'excited', 'nervous', 'calm', 'frustrated']
            for emotion in emotion_keywords:
                if emotion in action_text.lower():
                    scene.emotions.append(emotion)
            
            return last_character  # Keep the last character for dialogue
        
        # Check for camera directions
        camera_keywords = ['CLOSE-UP', 'WIDE SHOT', 'MEDIUM SHOT', 'OVER-THE-SHOULDER', 
                          'POV', 'CAMERA', 'TRACKING', 'PAN', 'TILT', 'ZOOM']
        if any(keyword in line.upper() for keyword in camera_keywords):
            scene.camera_notes.append(line)
            return None  # Clear last character
        
        # Otherwise, treat as scene description
        if line and not line.startswith('#'):  # Ignore comments
            scene.description += line + ' '
            return None  # Clear last character
        
        return last_character  # Return the last character unchanged
    
    def _extract_characters(self, scenes: List[SceneInfo]) -> List[CharacterInfo]:
        """Extract character information from scenes."""
        character_data = {}
        
        for scene in scenes:
            for dialogue in scene.dialogue:
                char_name = dialogue["character"]
                
                if char_name not in character_data:
                    character_data[char_name] = CharacterInfo(
                        name=char_name,
                        first_appearance=scene.scene_number
                    )
                
                char_info = character_data[char_name]
                char_info.dialogue_count += 1
                char_info.last_appearance = scene.scene_number
                
                # Extract traits from dialogue
                self._extract_character_traits(char_info, dialogue["text"])
        
        # Extract character descriptions from scene descriptions
        for scene in scenes:
            self._extract_character_descriptions(character_data, scene.description)
        
        return list(character_data.values())
    
    def _extract_character_traits(self, character: CharacterInfo, dialogue: str):
        """Extract character traits from dialogue."""
        doc = self.nlp(dialogue)
        
        # Extract personality traits
        personality_keywords = {
            'confident': ['confident', 'sure', 'certain', 'definitely'],
            'nervous': ['nervous', 'worried', 'anxious', 'scared'],
            'angry': ['angry', 'mad', 'furious', 'rage'],
            'sad': ['sad', 'depressed', 'miserable', 'unhappy'],
            'happy': ['happy', 'joyful', 'cheerful', 'excited'],
            'intelligent': ['smart', 'clever', 'brilliant', 'genius'],
            'funny': ['funny', 'hilarious', 'comedy', 'joke']
        }
        
        for trait, keywords in personality_keywords.items():
            if any(keyword in dialogue.lower() for keyword in keywords):
                if trait not in character.traits:
                    character.traits[trait] = 0
                character.traits[trait] += 1
    
    def _extract_character_descriptions(self, character_data: Dict[str, CharacterInfo], description: str):
        """Extract character descriptions from scene descriptions."""
        doc = self.nlp(description)
        
        # Look for character descriptions
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                char_name = ent.text.upper()
                if char_name in character_data:
                    # Extract surrounding context for description
                    start = max(0, ent.start_char - 50)
                    end = min(len(description), ent.end_char + 50)
                    context = description[start:end]
                    
                    if not character_data[char_name].description:
                        character_data[char_name].description = context.strip()
    
    def _rank_characters(self, characters: List[CharacterInfo], scenes: List[SceneInfo]) -> List[CharacterInfo]:
        """Rank characters by importance based on dialogue frequency and scene presence."""
        total_dialogue = sum(char.dialogue_count for char in characters)
        total_scenes = len(scenes)
        
        for character in characters:
            # Calculate importance score
            dialogue_score = character.dialogue_count / total_dialogue if total_dialogue > 0 else 0
            scene_presence = (character.last_appearance - character.first_appearance + 1) / total_scenes
            trait_diversity = len(character.traits) / 10  # Normalize trait count
            
            character.importance_score = (
                dialogue_score * 0.5 +
                scene_presence * 0.3 +
                trait_diversity * 0.2
            )
        
        # Sort by importance score
        return sorted(characters, key=lambda x: x.importance_score, reverse=True)
    
    def extract_character_relationships(self, characters: List[CharacterInfo], scenes: List[SceneInfo]) -> Dict[str, List[str]]:
        """Extract character relationships from dialogue and scene context."""
        relationships = {}
        
        for character in characters:
            relationships[character.name] = []
        
        # Analyze dialogue for relationship indicators
        for scene in scenes:
            for i, dialogue in enumerate(scene.dialogue):
                char_name = dialogue["character"]
                text = dialogue["text"].lower()
                
                # Look for relationship keywords
                relationship_keywords = {
                    'friend': ['friend', 'buddy', 'pal'],
                    'family': ['brother', 'sister', 'mother', 'father', 'mom', 'dad', 'son', 'daughter'],
                    'romantic': ['love', 'darling', 'honey', 'sweetheart', 'boyfriend', 'girlfriend'],
                    'enemy': ['enemy', 'hate', 'kill', 'destroy', 'fight'],
                    'colleague': ['boss', 'employee', 'worker', 'colleague', 'partner']
                }
                
                for relationship_type, keywords in relationship_keywords.items():
                    if any(keyword in text for keyword in keywords):
                        # Find other characters in the same scene
                        for other_dialogue in scene.dialogue:
                            if other_dialogue["character"] != char_name:
                                other_char = other_dialogue["character"]
                                if other_char not in relationships[char_name]:
                                    relationships[char_name].append(f"{relationship_type}:{other_char}")
        
        return relationships
    
    def export_character_database(self, characters: List[CharacterInfo], output_path: str):
        """Export character database to JSON file."""
        import json
        
        character_data = []
        for char in characters:
            character_data.append({
                'name': char.name,
                'description': char.description,
                'traits': char.traits,
                'importance_score': char.importance_score,
                'dialogue_count': char.dialogue_count,
                'first_appearance': char.first_appearance,
                'last_appearance': char.last_appearance,
                'relationships': char.relationships
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(character_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Character database exported to: {output_path}")
    
    def get_script_statistics(self, characters: List[CharacterInfo], scenes: List[SceneInfo]) -> Dict[str, Any]:
        """Get comprehensive script statistics."""
        total_dialogue = sum(char.dialogue_count for char in characters)
        total_scenes = len(scenes)
        
        return {
            'total_characters': len(characters),
            'total_scenes': total_scenes,
            'total_dialogue_lines': total_dialogue,
            'average_dialogue_per_scene': total_dialogue / total_scenes if total_scenes > 0 else 0,
            'main_characters': [char.name for char in characters[:5]],  # Top 5 characters
            'scene_locations': list(set(scene.location for scene in scenes if scene.location)),
            'time_periods': list(set(scene.time_of_day for scene in scenes if scene.time_of_day))
        }


# Example usage and testing
if __name__ == "__main__":
    parser = ScriptParser()
    
    # Example script content for testing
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
    
    # Test parsing
    with open("test_script.txt", "w") as f:
        f.write(sample_script)
    
    characters, scenes = parser.parse_script("test_script.txt")
    
    print("Characters found:")
    for char in characters:
        print(f"- {char.name}: {char.importance_score:.2f} importance")
    
    print(f"\nScenes found: {len(scenes)}")
    for scene in scenes:
        print(f"- Scene {scene.scene_number}: {scene.header}")
    
    # Clean up
    os.remove("test_script.txt")
