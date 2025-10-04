"""
Storyboard Analyzer Module for AI Video Generation System.
Analyzes storyboard images to identify characters and match them to character database.
"""

import os
import cv2
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path
from dataclasses import dataclass
import face_recognition
from deepface import DeepFace
from PIL import Image
import torch
from sklearn.metrics.pairwise import cosine_similarity
from loguru import logger
from .config import config


@dataclass
class DetectedFace:
    """Information about a detected face in storyboard."""
    face_id: str
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    confidence: float
    embedding: Optional[np.ndarray] = None
    character_match: Optional[str] = None
    match_confidence: float = 0.0


@dataclass
class StoryboardFrame:
    """Information about a storyboard frame."""
    frame_id: str
    image_path: str
    bbox: Tuple[int, int, int, int]  # Frame boundaries in storyboard
    detected_faces: List[DetectedFace]
    scene_description: str = ""
    characters_present: List[str] = None
    
    def __post_init__(self):
        if self.characters_present is None:
            self.characters_present = []


@dataclass
class CharacterMatch:
    """Character matching result."""
    character_id: str
    character_name: str
    confidence: float
    face_id: str
    similarity_score: float


class StoryboardAnalyzer:
    """Analyzes storyboard images for character identification."""
    
    def __init__(self, face_model: str = "Facenet"):
        """Initialize storyboard analyzer."""
        self.face_model = face_model
        self.character_database = {}
        self.face_encodings = {}
        
        # Face detection parameters
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        logger.info(f"StoryboardAnalyzer initialized with face model: {face_model}")
    
    def load_character_database(self, characters: List[Dict[str, Any]]):
        """Load character database with reference images and embeddings."""
        logger.info(f"Loading {len(characters)} characters into database")
        
        for character in characters:
            character_id = character.get('id', '')
            name = character.get('name', '')
            reference_images = character.get('reference_images', [])
            face_embeddings = character.get('face_embeddings', [])
            
            if not reference_images:
                logger.warning(f"No reference images for character: {name}")
                continue
            
            # Extract face embeddings from reference images
            embeddings = self._extract_reference_embeddings(reference_images)
            
            self.character_database[character_id] = {
                'name': name,
                'reference_images': reference_images,
                'embeddings': embeddings,
                'face_encodings': self._extract_face_encodings(reference_images)
            }
            
            logger.info(f"Loaded character: {name} with {len(embeddings)} embeddings")
    
    def _extract_reference_embeddings(self, reference_images: List[str]) -> List[np.ndarray]:
        """Extract face embeddings from reference images."""
        embeddings = []
        
        for img_path in reference_images:
            try:
                if not os.path.exists(img_path):
                    continue
                
                # Load and preprocess image
                img = cv2.imread(img_path)
                if img is None:
                    continue
                
                # Extract face embedding using DeepFace
                embedding = DeepFace.represent(
                    img_path=img_path,
                    model_name=self.face_model,
                    enforce_detection=False
                )
                
                if embedding:
                    embeddings.append(np.array(embedding[0]['embedding']))
                    
            except Exception as e:
                logger.error(f"Failed to extract embedding from {img_path}: {e}")
                continue
        
        return embeddings
    
    def _extract_face_encodings(self, reference_images: List[str]) -> List[np.ndarray]:
        """Extract face encodings using face_recognition library."""
        encodings = []
        
        for img_path in reference_images:
            try:
                if not os.path.exists(img_path):
                    continue
                
                # Load image
                image = face_recognition.load_image_file(img_path)
                
                # Find face locations
                face_locations = face_recognition.face_locations(image)
                
                if face_locations:
                    # Get face encodings
                    face_encodings = face_recognition.face_encodings(image, face_locations)
                    encodings.extend(face_encodings)
                    
            except Exception as e:
                logger.error(f"Failed to extract face encoding from {img_path}: {e}")
                continue
        
        return encodings
    
    def analyze_storyboard(self, storyboard_path: str, 
                          scene_description: str = "") -> List[StoryboardFrame]:
        """Analyze storyboard image and extract character information."""
        logger.info(f"Analyzing storyboard: {storyboard_path}")
        
        if not os.path.exists(storyboard_path):
            raise FileNotFoundError(f"Storyboard file not found: {storyboard_path}")
        
        # Load and preprocess storyboard image
        storyboard_img = cv2.imread(storyboard_path)
        if storyboard_img is None:
            raise ValueError(f"Could not load storyboard image: {storyboard_path}")
        
        # Detect frames in storyboard
        frames = self._detect_storyboard_frames(storyboard_img)
        logger.info(f"Detected {len(frames)} frames in storyboard")
        
        # Analyze each frame
        analyzed_frames = []
        for i, frame_bbox in enumerate(frames):
            frame_id = f"frame_{i+1}"
            
            # Extract frame image
            x, y, w, h = frame_bbox
            frame_img = storyboard_img[y:y+h, x:x+w]
            
            # Save frame image
            frame_path = self._save_frame_image(frame_img, frame_id, storyboard_path)
            
            # Detect faces in frame
            detected_faces = self._detect_faces_in_frame(frame_img)
            
            # Match faces to characters
            matched_faces = self._match_faces_to_characters(detected_faces)
            
            # Create frame info
            frame_info = StoryboardFrame(
                frame_id=frame_id,
                image_path=frame_path,
                bbox=frame_bbox,
                detected_faces=matched_faces,
                scene_description=scene_description
            )
            
            # Extract characters present
            frame_info.characters_present = [face.character_match for face in matched_faces 
                                           if face.character_match]
            
            analyzed_frames.append(frame_info)
        
        return analyzed_frames
    
    def _detect_storyboard_frames(self, image: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect individual frames within storyboard image."""
        frames = []
        
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Try multiple frame detection methods
        frames = self._detect_frames_by_contours(gray)
        
        if len(frames) < 2:
            # Fallback to grid-based detection
            frames = self._detect_frames_by_grid(gray)
        
        if len(frames) < 2:
            # Fallback to simple division
            frames = self._detect_frames_simple_division(gray)
        
        return frames
    
    def _detect_frames_by_contours(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect frames using contour detection."""
        frames = []
        
        # Apply threshold
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # Filter contours by area and shape
        min_area = (gray.shape[0] * gray.shape[1]) * 0.01
        max_area = (gray.shape[0] * gray.shape[1]) * 0.8
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if min_area < area < max_area:
                x, y, w, h = cv2.boundingRect(contour)
                aspect_ratio = w / h if h > 0 else 0
                
                # Check if contour is roughly rectangular
                if 0.3 < aspect_ratio < 3.0:
                    frames.append((x, y, w, h))
        
        return frames
    
    def _detect_frames_by_grid(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Detect frames using grid-based approach."""
        h, w = gray.shape
        frames = []
        
        # Try different grid configurations
        grid_configs = [(2, 3), (3, 2), (2, 2), (3, 3), (1, 4), (1, 6)]
        
        for rows, cols in grid_configs:
            if rows * cols > 12:  # Limit to 12 frames max
                continue
            
            grid_frames = []
            for row in range(rows):
                for col in range(cols):
                    y1 = int(row * h / rows)
                    y2 = int((row + 1) * h / rows)
                    x1 = int(col * w / cols)
                    x2 = int((col + 1) * w / cols)
                    
                    if y2 - y1 > 50 and x2 - x1 > 50:  # Minimum frame size
                        grid_frames.append((x1, y1, x2 - x1, y2 - y1))
            
            if len(grid_frames) >= 2:
                frames = grid_frames
                break
        
        return frames
    
    def _detect_frames_simple_division(self, gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """Simple frame detection by dividing image."""
        h, w = gray.shape
        frames = []
        
        # Try 2x3 grid
        for row in range(2):
            for col in range(3):
                y1 = int(row * h / 2)
                y2 = int((row + 1) * h / 2)
                x1 = int(col * w / 3)
                x2 = int((col + 1) * w / 3)
                
                frames.append((x1, y1, x2 - x1, y2 - y1))
        
        return frames
    
    def _save_frame_image(self, frame_img: np.ndarray, frame_id: str, 
                         storyboard_path: str) -> str:
        """Save frame image to file."""
        # Create output directory
        storyboard_dir = Path(storyboard_path).parent / "frames"
        storyboard_dir.mkdir(exist_ok=True)
        
        # Save frame
        frame_path = storyboard_dir / f"{frame_id}.png"
        cv2.imwrite(str(frame_path), frame_img)
        
        return str(frame_path)
    
    def _detect_faces_in_frame(self, frame_img: np.ndarray) -> List[DetectedFace]:
        """Detect faces in a single frame."""
        faces = []
        
        try:
            # Convert to RGB for face_recognition
            rgb_frame = cv2.cvtColor(frame_img, cv2.COLOR_BGR2RGB)
            
            # Detect face locations
            face_locations = face_recognition.face_locations(rgb_frame)
            
            for i, (top, right, bottom, left) in enumerate(face_locations):
                face_id = f"face_{i+1}"
                
                # Extract face region
                face_img = rgb_frame[top:bottom, left:right]
                
                # Get face encoding
                face_encodings = face_recognition.face_encodings(face_img)
                
                if face_encodings:
                    face_encoding = face_encodings[0]
                    
                    # Calculate confidence (simplified)
                    confidence = 0.8  # face_recognition doesn't provide confidence
                    
                    face = DetectedFace(
                        face_id=face_id,
                        bbox=(left, top, right - left, bottom - top),
                        confidence=confidence,
                        embedding=face_encoding
                    )
                    
                    faces.append(face)
        
        except Exception as e:
            logger.error(f"Face detection failed: {e}")
        
        return faces
    
    def _match_faces_to_characters(self, detected_faces: List[DetectedFace]) -> List[DetectedFace]:
        """Match detected faces to characters in database."""
        matched_faces = []
        
        for face in detected_faces:
            if face.embedding is None:
                matched_faces.append(face)
                continue
            
            best_match = None
            best_confidence = 0.0
            
            # Try face_recognition matching first
            for char_id, char_data in self.character_database.items():
                if not char_data.get('face_encodings'):
                    continue
                
                # Compare with face encodings
                face_distances = face_recognition.face_distance(
                    char_data['face_encodings'], 
                    face.embedding
                )
                
                if len(face_distances) > 0:
                    min_distance = min(face_distances)
                    confidence = max(0, 1 - min_distance)  # Convert distance to confidence
                    
                    if confidence > best_confidence and confidence > 0.6:  # Threshold
                        best_confidence = confidence
                        best_match = char_data['name']
            
            # If no match with face_recognition, try DeepFace
            if not best_match and face.embedding is not None:
                best_match, best_confidence = self._match_with_deepface(face)
            
            # Update face with match
            face.character_match = best_match
            face.match_confidence = best_confidence
            
            matched_faces.append(face)
        
        return matched_faces
    
    def _match_with_deepface(self, face: DetectedFace) -> Tuple[Optional[str], float]:
        """Match face using DeepFace."""
        try:
            # This would require saving the face image temporarily
            # For now, return no match
            return None, 0.0
        except Exception as e:
            logger.error(f"DeepFace matching failed: {e}")
            return None, 0.0
    
    def identify_characters_in_scene(self, storyboard_frames: List[StoryboardFrame]) -> List[CharacterMatch]:
        """Identify characters present in a scene based on storyboard analysis."""
        character_matches = []
        
        for frame in storyboard_frames:
            for face in frame.detected_faces:
                if face.character_match and face.match_confidence > 0.6:
                    # Find character ID
                    character_id = None
                    for char_id, char_data in self.character_database.items():
                        if char_data['name'] == face.character_match:
                            character_id = char_id
                            break
                    
                    if character_id:
                        match = CharacterMatch(
                            character_id=character_id,
                            character_name=face.character_match,
                            confidence=face.match_confidence,
                            face_id=face.face_id,
                            similarity_score=face.match_confidence
                        )
                        character_matches.append(match)
        
        return character_matches
    
    def get_character_confidence_scores(self, storyboard_frames: List[StoryboardFrame]) -> Dict[str, float]:
        """Get confidence scores for each character in the storyboard."""
        character_scores = {}
        
        for frame in storyboard_frames:
            for face in frame.detected_faces:
                if face.character_match and face.match_confidence > 0.6:
                    char_name = face.character_match
                    if char_name not in character_scores:
                        character_scores[char_name] = []
                    character_scores[char_name].append(face.match_confidence)
        
        # Calculate average confidence for each character
        avg_scores = {}
        for char_name, scores in character_scores.items():
            avg_scores[char_name] = sum(scores) / len(scores)
        
        return avg_scores
    
    def export_analysis_results(self, storyboard_frames: List[StoryboardFrame], 
                              output_path: str):
        """Export analysis results to JSON file."""
        import json
        
        results = {
            'total_frames': len(storyboard_frames),
            'frames': []
        }
        
        for frame in storyboard_frames:
            frame_data = {
                'frame_id': frame.frame_id,
                'image_path': frame.image_path,
                'bbox': frame.bbox,
                'scene_description': frame.scene_description,
                'characters_present': frame.characters_present,
                'detected_faces': []
            }
            
            for face in frame.detected_faces:
                face_data = {
                    'face_id': face.face_id,
                    'bbox': face.bbox,
                    'confidence': face.confidence,
                    'character_match': face.character_match,
                    'match_confidence': face.match_confidence
                }
                frame_data['detected_faces'].append(face_data)
            
            results['frames'].append(frame_data)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        logger.info(f"Analysis results exported to: {output_path}")


# Example usage and testing
if __name__ == "__main__":
    analyzer = StoryboardAnalyzer()
    
    # Test with sample data
    test_characters = [
        {
            'id': 'char_001',
            'name': 'John',
            'reference_images': ['path/to/john_ref1.png', 'path/to/john_ref2.png'],
            'face_embeddings': []
        }
    ]
    
    analyzer.load_character_database(test_characters)
    
    # Analyze storyboard
    try:
        frames = analyzer.analyze_storyboard("test_storyboard.png", "Test scene")
        print(f"Analyzed {len(frames)} frames")
        
        for frame in frames:
            print(f"Frame {frame.frame_id}: {len(frame.detected_faces)} faces detected")
            for face in frame.detected_faces:
                if face.character_match:
                    print(f"  - {face.character_match} (confidence: {face.match_confidence:.2f})")
    
    except Exception as e:
        print(f"Error: {e}")
