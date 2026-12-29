"""Fast checks on synthetic data; no model download or GPU needed."""
import json

import cv2
import numpy as np
import pytest

from main import load_queries
from vidsearch.index import Index, build_index
from vidsearch.video import list_videos, resize_frame, sample_frames


class ColourEncoder:
    """Stands in for CLIP: the vector of an image is its mean colour."""
    size, model_key, model_id, revision, device_name = 32, "fake", "fake", "0", "CPU"

    def encode_images(self, images):
        means = np.stack([image.reshape(-1, 3).mean(axis=0) for image in images])
        return means / np.linalg.norm(means, axis=1, keepdims=True)


def write_video(path, colours, fps=10):
    """One second of each BGR colour."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 180))
    for colour in colours:
        for _ in range(fps):
            writer.write(np.full((180, 320, 3), colour, np.uint8))
    writer.release()


RED, GREEN, BLUE = (0, 0, 255), (0, 255, 0), (255, 0, 0)


def test_index_returns_right_video_and_time(tmp_path):
    (tmp_path / "videos").mkdir()
    write_video(tmp_path / "videos" / "cam-a.mp4", [RED, RED, GREEN])
    write_video(tmp_path / "videos" / "cam-b.mp4", [RED, BLUE, RED])
    build_index(tmp_path / "videos", tmp_path / "index", ColourEncoder(), 2, "squash")
    index = Index(tmp_path / "index")  # reads everything back from disk
    video_id, time_s, _ = index.best(np.array([0, 1, 0], np.float32))
    assert video_id == "cam-a" and 2 <= time_s < 3
    video_id, time_s, _ = index.best(np.array([0, 0, 1], np.float32))
    assert video_id == "cam-b" and 1 <= time_s < 2


def test_sampling_times(tmp_path):
    write_video(tmp_path / "a.mp4", [RED] * 3)
    times = [t for t, _ in sample_frames(tmp_path / "a.mp4", 2)]
    assert times == pytest.approx([0, 0.5, 1, 1.5, 2, 2.5], abs=0.05)


def test_crop_loses_the_sides_but_squash_and_pad_keep_them():
    frame = np.zeros((180, 320, 3), np.uint8)
    frame[:, :40] = RED
    assert resize_frame(frame, 32, "crop").max() == 0
    assert resize_frame(frame, 32, "squash")[16, 0].tolist() == [255, 0, 0]
    assert resize_frame(frame, 32, "pad")[16, 0].tolist() == [255, 0, 0]


def test_bad_inputs_fail_clearly(tmp_path):
    with pytest.raises(SystemExit):
        list_videos(tmp_path)
    (tmp_path / "q.json").write_text(json.dumps([{"id": "x"}]))
    with pytest.raises(SystemExit):
        load_queries(tmp_path / "q.json")
