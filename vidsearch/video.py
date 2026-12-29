"""Video discovery, frame sampling and resizing."""
from pathlib import Path

import cv2
import numpy as np

VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def list_videos(folder):
    """Return {video_id: path}. The video ID is the file name without suffix."""
    folder = Path(folder)
    if not folder.is_dir():
        raise SystemExit(f"error: video folder not found: {folder}")
    videos = {}
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES:
            if path.stem in videos:
                raise SystemExit(f"error: two videos share the ID {path.stem!r}")
            videos[path.stem] = path
    if not videos:
        raise SystemExit(f"error: no videos found in {folder}")
    return videos


def sample_frames(path, fps):
    """Yield (time_s, BGR frame) about `fps` times per second.

    Times come from the container's presentation timestamps, not from
    frame_number / nominal_fps, so they stay right for variable frame rates.
    """
    capture = cv2.VideoCapture(str(path))
    native_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    step, due, number, previous = 1.0 / fps, 0.0, 0, -1.0
    try:
        while capture.grab():
            time_s = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if time_s <= previous:  # some containers report no timestamps
                time_s = number / native_fps
            previous = time_s
            number += 1
            if time_s + 1e-4 >= due:
                ok, frame = capture.retrieve()
                if ok:
                    yield time_s, frame
                    due = max(due + step, time_s + step / 2)
    finally:
        capture.release()


def resize_frame(frame, size, mode):
    """Fit a BGR frame into a size x size RGB square.

    crop:   CLIP's default, keeps the centre square and loses the sides
    squash: keeps everything but distorts the aspect ratio
    pad:    keeps everything undistorted but uses fewer pixels
    """
    height, width = frame.shape[:2]
    if mode == "crop":
        side = min(height, width)
        top, left = (height - side) // 2, (width - side) // 2
        frame = frame[top:top + side, left:left + side]
    elif mode == "pad":
        scale = size / max(height, width)
        inner_w, inner_h = max(1, round(width * scale)), max(1, round(height * scale))
        inner = cv2.resize(frame, (inner_w, inner_h), interpolation=cv2.INTER_AREA)
        frame = np.full((size, size, 3), 127, np.uint8)
        top, left = (size - inner_h) // 2, (size - inner_w) // 2
        frame[top:top + inner_h, left:left + inner_w] = inner
    elif mode != "squash":
        raise ValueError(f"unknown resize mode: {mode}")
    if frame.shape[:2] != (size, size):
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
