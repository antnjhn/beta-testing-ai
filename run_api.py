#!/usr/bin/env python3
"""
API Server Runner for AI Video Generation System.
Starts the FastAPI server for React frontend integration.
"""

import uvicorn
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

if __name__ == "__main__":
    # Run the API server
    uvicorn.run(
        "src.api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload for development
        log_level="info"
    )
