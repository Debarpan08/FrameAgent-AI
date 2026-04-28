"""
FrameAgent — FastAPI Backend
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from routes.scan import router as scan_router
from routes.search import router as search_router

# Ensure frames directory exists
FRAMES_DIR = os.path.join(os.path.dirname(__file__), "frames")
os.makedirs(FRAMES_DIR, exist_ok=True)

app = FastAPI(title="FrameAgent API", version="1.0.0")

# Allow any origin so the frontend (file:// or localhost) can call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve extracted frame images as static files at /frames/<video_id>/<frame>.jpg
app.mount("/frames", StaticFiles(directory=FRAMES_DIR), name="frames")

# API routes
app.include_router(scan_router)
app.include_router(search_router)


@app.get("/")
async def root():
    return {"status": "ok", "message": "FrameAgent API is running"}


@app.get("/health")
async def health():
    return {"status": "healthy"}
