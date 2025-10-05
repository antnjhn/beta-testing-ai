# 🎬 AI Video Generation System - Complete User Guide

## 🚀 **How to Run the Program**

### **Method 1: Using the API Server (Recommended)**

#### **Step 1: Start the API Server**
```bash
cd ai_video_generator
python run_api.py
```

The server will start on `http://localhost:8000` and you'll see:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     Application startup complete.
```

#### **Step 2: Upload Script and Create Project**
```bash
# Upload a text script
curl -X POST "http://localhost:8000/api/projects" \
  -F "name=My Movie Project" \
  -F "script=@your_script.txt"

# Upload a PDF script
curl -X POST "http://localhost:8000/api/projects" \
  -F "name=My PDF Movie Project" \
  -F "script=@your_script.pdf"

# Upload script + storyboard
curl -X POST "http://localhost:8000/api/projects" \
  -F "name=Complete Project" \
  -F "script=@your_script.pdf" \
  -F "storyboard=@your_storyboard.jpg"
```

#### **Step 3: Run the AI Pipeline**
```bash
# Start the complete AI pipeline
curl -X POST "http://localhost:8000/api/projects/1/run"
```

#### **Step 4: Monitor Progress**
```bash
# Check project status
curl "http://localhost:8000/api/projects/1/status"

# Get project characters
curl "http://localhost:8000/api/projects/1/characters"

# List all projects
curl "http://localhost:8000/api/projects"
```

### **Method 2: Using the Command Line Interface**

#### **Step 1: Run the Main Application**
```bash
cd ai_video_generator
python src/main.py
```

#### **Step 2: Follow the Interactive Menu**
The CLI will guide you through:
1. Creating a project
2. Uploading script files
3. Running the AI pipeline
4. Viewing results

### **Method 3: Using Python Scripts Directly**

#### **Step 1: Run Example Pipeline**
```bash
cd ai_video_generator
python example_pipeline.py
```

#### **Step 2: Test PDF Support**
```bash
cd ai_video_generator
python test_pdf_support.py
```

#### **Step 3: Run System Tests**
```bash
cd ai_video_generator
python test_system.py
```

## 📁 **Supported File Formats**

### **Script Files**
- ✅ **Text files** (`.txt`) - Plain text screenplays
- ✅ **PDF files** (`.pdf`) - PDF screenplays with automatic text extraction

### **Storyboard Files**
- ✅ **Images** (`.jpg`, `.jpeg`, `.png`, `.gif`, `.bmp`)

## 🔧 **System Requirements**

### **Python Dependencies**
All dependencies are automatically installed, including:
- PyTorch (for AI models)
- Transformers/Diffusers (for image generation)
- spaCy (for NLP)
- FastAPI (for API server)
- PyPDF2/pdfplumber (for PDF support)
- OpenCV (for computer vision)

### **Hardware Requirements**
- **GPU**: Recommended (CUDA support for faster AI processing)
- **RAM**: 8GB+ recommended
- **Storage**: 10GB+ for models and generated content

## 📊 **API Endpoints Reference**

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | System health check |
| `/api/config` | GET | System configuration |
| `/api/projects` | POST | Create new project |
| `/api/projects` | GET | List all projects |
| `/api/projects/{id}` | GET | Get project details |
| `/api/projects/{id}/run` | POST | Run AI pipeline |
| `/api/projects/{id}/status` | GET | Check pipeline progress |
| `/api/projects/{id}/characters` | GET | Get project characters |
| `/api/projects/{id}/delete` | DELETE | Delete project |

## 🎭 **Complete Workflow Example**

### **1. Prepare Your Files**
- **Script**: `my_movie_script.pdf` (or `.txt`)
- **Storyboard**: `storyboard.jpg` (optional)

### **2. Start the System**
```bash
cd ai_video_generator
python run_api.py
```

### **3. Create Project**
```bash
curl -X POST "http://localhost:8000/api/projects" \
  -F "name=My Awesome Movie" \
  -F "script=@my_movie_script.pdf" \
  -F "storyboard=@storyboard.jpg"
```

**Response:**
```json
{
  "project_id": 1,
  "status": "created",
  "script_type": ".pdf",
  "storyboard": "/path/to/storyboard.jpg"
}
```

### **4. Run AI Pipeline**
```bash
curl -X POST "http://localhost:8000/api/projects/1/run"
```

### **5. Monitor Progress**
```bash
curl "http://localhost:8000/api/projects/1/status"
```

**Response:**
```json
{
  "project": {
    "id": 1,
    "name": "My Awesome Movie",
    "status": "processing"
  },
  "character_count": 2,
  "scene_count": 4,
  "video_count": 0,
  "completed_videos": 0
}
```

### **6. Get Results**
```bash
# Get extracted characters
curl "http://localhost:8000/api/projects/1/characters"

# Access generated files
# Characters: http://localhost:8000/static/characters/
# Videos: http://localhost:8000/static/videos/
```

## 🐛 **Troubleshooting**

### **Common Issues**

#### **1. Server Won't Start**
```bash
# Check if port 8000 is available
netstat -an | findstr :8000

# Try a different port
python run_api.py --port 8001
```

#### **2. Model Loading Issues**
- The system automatically falls back to smaller models if large ones fail
- Check logs for specific error messages
- Ensure you have sufficient disk space for model downloads

#### **3. PDF Parsing Issues**
- PDFs with complex layouts might not parse perfectly
- Try converting PDF to text first if issues persist
- Check PDF file isn't password protected

#### **4. Import Errors**
```bash
# Reinstall dependencies
pip install -r requirements.txt

# Install missing packages
pip install fastapi uvicorn PyPDF2 pdfplumber
```

## 📱 **React Frontend Integration**

### **Example React Code**
```javascript
// Create project
const createProject = async (name, scriptFile, storyboardFile) => {
  const formData = new FormData();
  formData.append('name', name);
  formData.append('script', scriptFile);
  if (storyboardFile) formData.append('storyboard', storyboardFile);
  
  const response = await fetch('http://localhost:8000/api/projects', {
    method: 'POST',
    body: formData
  });
  return response.json();
};

// Run pipeline
const runPipeline = async (projectId) => {
  const response = await fetch(`http://localhost:8000/api/projects/${projectId}/run`, {
    method: 'POST'
  });
  return response.json();
};

// Check status
const checkStatus = async (projectId) => {
  const response = await fetch(`http://localhost:8000/api/projects/${projectId}/status`);
  return response.json();
};
```

## 🎯 **Quick Start Commands**

```bash
# 1. Start the system
cd ai_video_generator
python run_api.py

# 2. Test the system
curl http://localhost:8000/api/health

# 3. Create a project
curl -X POST "http://localhost:8000/api/projects" \
  -F "name=Test Project" \
  -F "script=@sample_script.txt"

# 4. Run the pipeline
curl -X POST "http://localhost:8000/api/projects/1/run"

# 5. Check results
curl "http://localhost:8000/api/projects/1/status"
```

## 🎉 **You're Ready to Go!**

Your AI Video Generation System is now fully operational with:
- ✅ PDF script support
- ✅ Character extraction
- ✅ AI-powered video generation
- ✅ Complete API for frontend integration
- ✅ Robust error handling and fallbacks

Start creating amazing videos from your scripts! 🚀
