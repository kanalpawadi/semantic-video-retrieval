"""Build, save, load and query the frame index."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from .video import list_videos, resize_frame, sample_frames

VERSION = 1


def build_index(video_dir, out_dir, encoder, fps, resize, batch_size=32):
    videos = list_videos(video_dir)
    out_dir = Path(out_dir)
    start = time.perf_counter()
    vectors, video_numbers, times, video_ids = [], [], [], []

    for video_id, path in videos.items():
        batch, count = [], 0
        for time_s, frame in sample_frames(path, fps):
            batch.append(resize_frame(frame, encoder.size, resize))
            video_numbers.append(len(video_ids))
            times.append(time_s)
            count += 1
            if len(batch) == batch_size:
                vectors.append(encoder.encode_images(batch))
                batch = []
        if batch:
            vectors.append(encoder.encode_images(batch))
        if count:
            video_ids.append(video_id)
        print(f"{video_id}: {count} frames" if count else
              f"warning: {video_id} could not be decoded, skipped", file=sys.stderr)
    if not vectors:
        raise SystemExit("error: no frames could be decoded")

    out_dir.mkdir(parents=True, exist_ok=True)
    vectors = np.concatenate(vectors).astype(np.float16)
    np.savez(out_dir / "frames.npz", vectors=vectors,
             video_numbers=np.array(video_numbers, np.int32), times=np.array(times))
    seconds = time.perf_counter() - start
    manifest = {
        "version": VERSION,
        "model_key": encoder.model_key,
        "model_id": encoder.model_id,
        "weights_revision": encoder.revision,
        "device": encoder.device_name,
        "sample_fps": fps,
        "resize": resize,
        "video_ids": video_ids,
        "frames": len(times),
        "vector_size": int(vectors.shape[1]),
        "indexing_seconds": round(seconds, 2),
        "index_bytes": (out_dir / "frames.npz").stat().st_size,
    }
    # The manifest is written last, so an interrupted run never looks complete.
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class Index:
    def __init__(self, folder):
        folder = Path(folder)
        if not (folder / "manifest.json").is_file():
            raise SystemExit(f"error: no index in {folder}; run the index command first")
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["version"] != VERSION:
            raise SystemExit("error: index was built by another version; rebuild it")
        with np.load(folder / "frames.npz") as data:
            self.vectors = data["vectors"].astype(np.float32)
            self.video_numbers = data["video_numbers"]
            self.times = data["times"]

    def best(self, query_vector):
        """Return (video_id, time_s, cosine similarity) of the closest frame."""
        scores = self.vectors @ query_vector
        row = int(scores.argmax())
        video_id = self.manifest["video_ids"][self.video_numbers[row]]
        return video_id, float(self.times[row]), float(scores[row])
