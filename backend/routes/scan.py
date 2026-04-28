"""
POST /scan  — Stream + extract + embed a YouTube video (no download).
Streams progress back as Server-Sent Events (SSE).
"""
from __future__ import annotations

import asyncio
import json
import os
from typing import AsyncGenerator

from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from utils.video import get_stream_url, extract_frames
from utils.embedder import embed_images
from utils.index import build_index, video_exists

router = APIRouter()


class ScanRequest(BaseModel):
    url: str


def _sse(data: dict) -> str:
    return f"data: {json.dumps(data)}\n\n"


async def _scan_generator(url: str) -> AsyncGenerator[str, None]:
    loop = asyncio.get_event_loop()

    yield _sse({"stage": "resolving", "pct": 5, "label": "Resolving stream URL…"})

    # --- Resolve direct stream URL (no download, just metadata fetch) ---
    try:
        stream_url, video_id = await loop.run_in_executor(None, get_stream_url, url)
    except Exception as e:
        yield _sse({"stage": "error", "pct": 0, "label": f"Stream resolve failed: {e}"})
        return

    # Already indexed? skip re-scanning
    if video_exists(video_id):
        yield _sse({
            "stage": "done",
            "pct": 100,
            "label": "Already indexed! Start searching.",
            "video_id": video_id,
        })
        return

    yield _sse({"stage": "extracting", "pct": 20, "label": "Extracting frames from stream (1 fps)…"})

    # --- Frame extraction directly from the stream URL (no local file) ---
    try:
        frames = await loop.run_in_executor(None, extract_frames, stream_url, video_id, 1.0)
    except Exception as e:
        yield _sse({"stage": "error", "pct": 0, "label": f"Frame extraction failed: {e}"})
        return

    if not frames:
        yield _sse({"stage": "error", "pct": 0, "label": "No frames could be extracted from the video."})
        return

    total_frames = len(frames)
    yield _sse({
        "stage": "extracting",
        "pct": 35,
        "label": f"Extracted {total_frames} frames. Running AI embeddings…",
    })

    # --- Embedding in chunks so we can stream progress ---
    BATCH = 32
    all_embeddings = []

    for start in range(0, total_frames, BATCH):
        batch = frames[start : start + BATCH]
        paths = [f["frame_path"] for f in batch]

        partial_emb = await loop.run_in_executor(None, embed_images, paths)
        all_embeddings.append(partial_emb)

        done = min(start + BATCH, total_frames)
        pct = 35 + int((done / total_frames) * 55)  # 35%→90%
        yield _sse({
            "stage": "embedding",
            "pct": pct,
            "label": f"Embedding frames… {done}/{total_frames}",
        })

    import numpy as np
    embeddings = np.concatenate(all_embeddings, axis=0)

    yield _sse({"stage": "indexing", "pct": 95, "label": "Building semantic index…"})

    build_index(video_id, frames, embeddings)

    # No local file to clean up — stream was never written to disk

    yield _sse({
        "stage": "done",
        "pct": 100,
        "label": "Index ready. Start searching!",
        "video_id": video_id,
    })


@router.post("/scan")
async def scan_video(req: ScanRequest):
    return StreamingResponse(
        _scan_generator(req.url),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
