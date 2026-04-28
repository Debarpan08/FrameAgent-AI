# FrameAgent

> AI-powered YouTube frame search — scan any video, ask anything, get back the exact frames and timestamps.

## How it works

1. **Paste a YouTube URL** → yt-dlp downloads the video
2. **AI scans every frame** → OpenCV extracts 1 frame/sec, CLIP embeds each one
3. **Ask in plain English** → cosine similarity finds the best matching frames

## Setup

### 1. Install system dependencies

```bash
# ffmpeg is needed by yt-dlp for audio/video merging
sudo apt install ffmpeg
```

### 2. Install Python packages

```bash
cd backend
pip install -r requirements.txt
```

> **Note:** The first run downloads CLIP (≈300 MB PyTorch model). This is cached for future runs.

### 3. Start the backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Open the frontend

Open `frontend/index.html` in your browser (double-click or `file://` URL).

## Usage

1. Paste a YouTube URL in the **Scan Video** field and click **Scan Video**
2. Watch the real-time progress bar as frames are extracted and embedded
3. Once done, type a natural language query (e.g. `"person waving at crowd"`)
4. Click a result frame to jump directly to that moment on YouTube

## Project structure

```
youtubevideoextractor/
├── backend/
│   ├── main.py               # FastAPI app, CORS, static frames
│   ├── requirements.txt
│   ├── frames/               # Auto-created; stores extracted JPEG frames
│   ├── utils/
│   │   ├── video.py          # yt-dlp download + OpenCV frame extraction
│   │   ├── embedder.py       # CLIP image/text embedding
│   │   └── index.py          # In-memory cosine similarity index
│   └── routes/
│       ├── scan.py           # POST /scan  — SSE streaming progress
│       └── search.py         # POST /search — semantic frame retrieval
└── frontend/
    └── index.html            # Single-page UI, calls backend API
```

## API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/scan`  | POST   | `{ "url": "..." }` — streams SSE progress, returns `video_id` |
| `/search` | POST  | `{ "video_id": "...", "query": "..." }` — returns top-k frames |
| `/frames/<video_id>/<frame>.jpg` | GET | Static frame images |
