"""
POST /search  — Semantic search over indexed video frames.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from utils.embedder import embed_text
from utils.index import search_index, video_exists
from utils.video import format_timestamp

router = APIRouter()


class SearchRequest(BaseModel):
    video_id: str
    query: str
    top_k: int = 8


@router.post("/search")
async def search_frames(req: SearchRequest):
    if not video_exists(req.video_id):
        raise HTTPException(
            status_code=404,
            detail=f"Video '{req.video_id}' not found. Please scan it first.",
        )

    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    # Embed query text with CLIP
    query_embedding = embed_text(req.query.strip())

    # Search
    raw_results = search_index(req.video_id, query_embedding, top_k=req.top_k)

    # Enrich with formatted timestamps and YouTube deep-link
    results = []
    for r in raw_results:
        ts_sec = r["timestamp_sec"]
        results.append({
            "frame_url": r["frame_url"],
            "timestamp_sec": ts_sec,
            "timestamp_fmt": format_timestamp(ts_sec),
            "score": round(r["score"], 4),
        })

    return {"results": results, "query": req.query, "video_id": req.video_id}
