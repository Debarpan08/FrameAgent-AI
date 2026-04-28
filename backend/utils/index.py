"""
In-memory frame index with cosine similarity search.
"""
from __future__ import annotations

import numpy as np

# Global store: { video_id: { "frames": [...], "embeddings": np.ndarray } }
VIDEO_INDEX: dict[str, dict] = {}


def build_index(video_id: str, frames_meta: list[dict], embeddings: np.ndarray) -> None:
    """
    Store frame metadata and their CLIP embeddings.

    frames_meta: list of {frame_path, timestamp_sec, frame_url}
    embeddings:  numpy array of shape (N, D), already L2-normalized
    """
    VIDEO_INDEX[video_id] = {
        "frames": frames_meta,
        "embeddings": embeddings,
    }


def search_index(video_id: str, query_embedding: np.ndarray, top_k: int = 8) -> list[dict]:
    """
    Return the top-k frames most similar to the query embedding.

    query_embedding: shape (1, D), L2-normalized
    Returns list of {frame_url, timestamp_sec, score} sorted by score desc.
    """
    entry = VIDEO_INDEX.get(video_id)
    if entry is None:
        raise KeyError(f"Video '{video_id}' not found in index. Please scan first.")

    embeddings = entry["embeddings"]  # (N, D)
    frames = entry["frames"]

    # Cosine similarity = dot product (both sides are unit vectors)
    scores = (embeddings @ query_embedding.T).squeeze(-1)  # (N,)

    top_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in top_indices:
        frame = frames[idx]
        results.append({
            "frame_url": frame["frame_url"],
            "timestamp_sec": frame["timestamp_sec"],
            "score": float(scores[idx]),
        })

    return results


def video_exists(video_id: str) -> bool:
    return video_id in VIDEO_INDEX
