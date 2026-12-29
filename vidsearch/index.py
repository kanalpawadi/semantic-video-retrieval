"""Build, save, load and query the frame index."""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .motion import background_of, motion_boxes, shrink
from .order import order_scores
from .parallel import in_background, ordered_map
from .video import list_videos, resize_frame, sample_frames

VERSION = 3
WINDOW = 120  # sampled frames used to estimate the background
JPEG_QUALITY = 80
WORKERS = min(8, os.cpu_count() or 1)  # threads for resizing and JPEG work
READY_FRAMES = 2 * WINDOW  # finished frames that may wait for the encoder, about 1.2 MB each


def frame_views(path, fps, size, resize, views, pool=None, ahead=WORKERS):
    """Yield (time_s, boxes, images, jpeg) per sampled frame. The whole frame comes first."""
    if views == "whole":
        for time_s, frame in sample_frames(path, fps):
            yield time_s, [(0, 0, 0)], [resize_frame(frame, size, resize)], None
        return

    # Frames wait for the background as JPEGs: raw 1080p frames would need 750 MB a minute.
    # The same JPEGs are saved in the index, so search can look closely at its top candidates.
    def prepare(sample):
        time_s, frame = sample
        jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1]
        return time_s, jpeg, resize_frame(frame, size, resize), shrink(frame)

    def finish(prepared, background):
        time_s, jpeg, whole, small = prepared
        frame = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
        boxes = motion_boxes(small, background, frame.shape)
        crops = [resize_frame(frame[t:t + s, x:x + s], size, "squash") for x, t, s in boxes]
        return time_s, [(0, 0, 0)] + boxes, [whole] + crops, jpeg

    def finish_all(chunk, small_frames):
        background = background_of(small_frames)
        return ordered_map(pool, lambda prepared: finish(prepared, background), chunk, ahead)

    chunk, recent = [], []
    for prepared in ordered_map(pool, prepare, sample_frames(path, fps), ahead):
        chunk.append(prepared)
        recent = (recent + [prepared[3]])[-WINDOW:]
        if len(chunk) == WINDOW:
            yield from finish_all(chunk, recent)
            chunk = []
    if chunk:  # a short last chunk still sees the previous frames' background
        yield from finish_all(chunk, recent)


def build_index(video_dir, out_dir, encoder, fps, resize, views="motion", batch_size=64,
                workers=WORKERS):
    """Index a folder. The result does not depend on `workers`; 1 does one thing at a time."""
    videos = list_videos(video_dir)
    out_dir = Path(out_dir)
    start = time.perf_counter()
    vectors, batch = [], []
    video_ids, frame_videos, times, view_frames, view_boxes = [], [], [], [], []

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "manifest.json").unlink(missing_ok=True)
    frame_file = open(out_dir / "frames.bin", "wb")
    offsets = [0]
    pool = ThreadPoolExecutor(workers) if workers > 1 else None

    def all_views():
        for video_id, path in videos.items():
            for view in frame_views(path, fps, encoder.size, resize, views, pool, workers):
                yield video_id, view

    # With a pool, videos are read in the background while this thread feeds the encoder.
    stream = in_background(all_views(), READY_FRAMES) if pool else all_views()
    for video_id, (time_s, boxes, images, jpeg) in stream:
        if video_id not in video_ids:
            video_ids.append(video_id)
        view_frames += [len(times)] * len(images)
        view_boxes += boxes
        frame_videos.append(len(video_ids) - 1)
        times.append(time_s)
        offsets.append(offsets[-1] + (0 if jpeg is None else frame_file.write(jpeg.tobytes())))
        batch += images
        while len(batch) >= batch_size:
            vectors.append(encoder.encode_images(batch[:batch_size]))
            batch = batch[batch_size:]
    for video_id in videos:
        count = frame_videos.count(video_ids.index(video_id)) if video_id in video_ids else 0
        print(f"{video_id}: {count} frames" if count else
              f"warning: {video_id} could not be decoded, skipped", file=sys.stderr)
    frame_file.close()
    if pool:
        pool.shutdown()
    if batch:
        vectors.append(encoder.encode_images(batch))
    if not vectors:
        raise SystemExit("error: no frames could be decoded")

    vectors = np.concatenate(vectors).astype(np.float16)
    np.savez(out_dir / "frames.npz", vectors=vectors,
             view_frames=np.array(view_frames, np.int32),
             view_boxes=np.array(view_boxes, np.int32),
             frame_videos=np.array(frame_videos, np.int32), times=np.array(times),
             frame_offsets=np.array(offsets, np.int64))
    seconds = time.perf_counter() - start
    manifest = {
        "version": VERSION,
        "model_key": encoder.model_key,
        "model_id": encoder.model_id,
        "weights_revision": encoder.revision,
        "device": encoder.device_name,
        "sample_fps": fps,
        "resize": resize,
        "views": views,
        "video_ids": video_ids,
        "frames": len(times),
        "encoded_views": len(vectors),
        "vector_size": int(vectors.shape[1]),
        "workers": workers,
        "indexing_seconds": round(seconds, 2),
        "index_bytes": (out_dir / "frames.npz").stat().st_size,
        "stored_frame_bytes": offsets[-1],
    }
    # The manifest is written last, so an interrupted run never looks complete.
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class Index:
    def __init__(self, folder):
        folder = self.folder = Path(folder)
        if not (folder / "manifest.json").is_file():
            raise SystemExit(f"error: no index in {folder}; run the index command first")
        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["version"] != VERSION:
            raise SystemExit("error: index was built by another version; rebuild it")
        with np.load(folder / "frames.npz") as data:
            self.vectors = data["vectors"].astype(np.float32)
            self.view_frames = data["view_frames"]
            self.view_boxes = data["view_boxes"]
            self.frame_videos = data["frame_videos"]
            self.times = data["times"]
            self.frame_offsets = data["frame_offsets"]
        # Views of one frame are stored together, whole frame first.
        self.first_view = np.searchsorted(self.view_frames, np.arange(len(self.times)))
        self.is_crop = np.ones(len(self.vectors), bool)
        self.is_crop[self.first_view] = False

    @property
    def has_frames(self):
        return self.frame_offsets[-1] > 0

    def frame_image(self, frame):
        """Return a stored frame as a BGR image."""
        start, end = self.frame_offsets[frame:frame + 2]
        with open(self.folder / "frames.bin", "rb") as file:
            file.seek(start)
            data = np.frombuffer(file.read(end - start), np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_COLOR)

    def score_frames(self, query_vector):
        """Return (frame scores, best crop per frame).

        A frame scores the mean of its whole-frame similarity and its best crop's similarity:
        the whole frame knows the place, the crop shows the detail. Frames without crops use
        the whole-frame similarity alone.
        """
        similarity = self.vectors @ query_vector
        whole = similarity[self.first_view]
        crops = np.where(self.is_crop, similarity, -np.inf)
        best = np.maximum.reduceat(crops, self.first_view)
        best = np.where(np.isfinite(best), best, whole)
        return (whole + best) / 2, similarity

    def video_of(self, frame):
        return self.manifest["video_ids"][self.frame_videos[frame]]

    def best(self, query_vector):
        """Return (video_id, time_s, score) of the best frame."""
        scores, _ = self.score_frames(query_vector)
        frame = int(scores.argmax())
        return self.video_of(frame), float(self.times[frame]), float(scores[frame])

    def ranked(self, query_vector, count, gap_s=2.0, order=None):
        """Return the best frames as dicts, skipping near-duplicates within gap_s seconds.

        order is None or ("before" or "after", vector of the other event).
        """
        scores, similarity = self.score_frames(query_vector)
        if order is not None:
            relation, other_vector = order
            scores = order_scores(scores, self.score_frames(other_vector)[0], relation,
                                  self.frame_videos)
        results = []
        for frame in np.argsort(-scores, kind="stable"):  # ties: earliest first
            video_id, time_s = self.video_of(frame), float(self.times[frame])
            if any(r["video_id"] == video_id and abs(r["time_s"] - time_s) < gap_s
                   for r in results):
                continue
            views = np.flatnonzero((self.view_frames == frame) & self.is_crop)
            box = (self.view_boxes[views[similarity[views].argmax()]].tolist()
                   if len(views) else None)
            results.append({"video_id": video_id, "time_s": time_s,
                            "score": float(scores[frame]), "best_crop": box,
                            "frame": int(frame)})
            if len(results) == count:
                break
        return results
