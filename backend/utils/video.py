import os
import re
import cv2
import yt_dlp


FRAMES_DIR = os.path.join(os.path.dirname(__file__), "..", "frames")


def _sanitize_id(video_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", video_id)


def get_stream_url(url: str) -> tuple[str, str]:
    """
    Resolve a YouTube URL to a direct streamable video URL via yt-dlp.
    Returns (stream_url, video_id).
    No file is downloaded — yt-dlp only fetches metadata/manifest.
    """
    ydl_opts = {
        # Prefer H.264 (avc1) <= 720p for best compatibility with OpenCV
        "format": "bestvideo[vcodec^=avc1][height<=720]/bestvideo[ext=mp4][height<=720]/bestvideo[height<=720]/bestvideo/best",
        "quiet": True,
        "no_warnings": True,
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=False)   # <-- key: download=False
        video_id = info["id"]

        # Pick the best single-format URL from the resolved formats
        if "url" in info:
            stream_url = info["url"]
        elif "formats" in info:
            # Prefer mp4, fallback to whatever is available
            mp4_formats = [
                f for f in info["formats"]
                if f.get("ext") == "mp4" and f.get("url")
            ]
            chosen = mp4_formats[-1] if mp4_formats else info["formats"][-1]
            stream_url = chosen["url"]
        else:
            raise RuntimeError("Could not extract a playable stream URL from yt-dlp info.")

    return stream_url, video_id


def extract_frames(source: str, video_id: str, fps: float = 1.0) -> list[dict]:
    """
    Extract frames at `fps` frames-per-second from a video.
    `source` can be either a local file path OR a direct HTTP stream URL.
    Saves images to FRAMES_DIR/<video_id>/.
    Returns list of {"frame_path": str, "timestamp_sec": float, "frame_url": str}.
    """
    safe_id = _sanitize_id(video_id)
    out_dir = os.path.join(FRAMES_DIR, safe_id)
    os.makedirs(out_dir, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source: {source}")

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        video_fps = 25.0

    frame_interval = int(round(video_fps / fps))  # extract every N frames
    frame_index = 0
    extracted = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_index % frame_interval == 0:
            timestamp_sec = frame_index / video_fps
            frame_num = len(extracted)
            filename = f"frame_{frame_num:05d}.jpg"
            frame_path = os.path.join(out_dir, filename)
            cv2.imwrite(frame_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            extracted.append({
                "frame_path": frame_path,
                "timestamp_sec": round(timestamp_sec, 3),
                "frame_url": f"/frames/{safe_id}/{filename}",
            })

        frame_index += 1

    cap.release()
    return extracted


def format_timestamp(seconds: float) -> str:
    """Convert seconds to MM:SS or H:MM:SS string."""
    total = int(seconds)
    h = total // 3600
    m = (total % 3600) // 60
    s = total % 60
    if h > 0:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"
