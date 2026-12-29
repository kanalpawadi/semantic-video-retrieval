"""Fast checks on synthetic data; no model download or GPU needed."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest
import torch

from main import answer_queries, load_queries
from vidsearch import index as index_module
from vidsearch.index import Index, build_index
from vidsearch.order import split_order
from vidsearch.parallel import in_background, ordered_map
from vidsearch.rerank import CANDIDATES, candidate_image, combine
from vidsearch.verify import THRESHOLD, any_match, to_patches
from vidsearch.motion import background_of, motion_boxes, shrink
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


def write_small_mover(path, colour, seconds=8, fps=10):
    """A 60-pixel square crosses a grey 1280x720 scene between 4 and 8 seconds."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (1280, 720))
    for number in range(seconds * fps):
        frame = np.full((720, 1280, 3), 128, np.uint8)
        if number >= 4 * fps:
            left = 100 + 25 * (number - 4 * fps)
            frame[400:460, left:left + 60] = colour
        writer.write(frame)
    writer.release()


def test_small_moving_object_is_found(tmp_path):
    """Stage 2 failure: a small object vanishes in the whole frame (Q05, Q11).

    The distractor is slightly red everywhere; the target is a tiny pure red square.
    """
    (tmp_path / "videos").mkdir()
    write_video(tmp_path / "videos" / "distractor.mp4", [(126, 126, 131)] * 3)
    write_small_mover(tmp_path / "videos" / "target.mp4", RED)
    red = np.array([1, 0, 0], np.float32)
    found = {}
    for views in ("whole", "motion"):
        build_index(tmp_path / "videos", tmp_path / views, ColourEncoder(), 2, "squash", views)
        found[views] = Index(tmp_path / views).best(red)
    assert found["whole"][0] == "distractor"  # the failure
    assert found["motion"][0] == "target" and found["motion"][1] >= 4  # the fix


def test_motion_box_contains_the_object_and_stays_inside_the_frame():
    empty = np.full((720, 1280, 3), 128, np.uint8)
    moved = empty.copy()
    moved[680:720, 1240:1280] = RED  # in the corner
    background = background_of([shrink(empty)] * 5 + [shrink(moved)])
    (left, top, side), = motion_boxes(shrink(moved), background, moved.shape)
    assert left <= 1240 and top <= 680 and left + side == 1280 and top + side == 720
    assert motion_boxes(shrink(empty), background, empty.shape) == []


def test_second_pass_can_overrule_the_first_but_needs_evidence():
    """Stage 2 failure: H08's correct frame was third on similarity."""
    similarities = np.linspace(0.20, 0.18, CANDIDATES)
    answers = np.full(CANDIDATES, -1.0)
    assert combine(similarities, answers).argmax() == 0  # no opinion: keep the first pass
    answers[2] = 1.0
    assert combine(similarities, answers).argmax() == 2


def test_stored_frame_matches_the_video(tmp_path):
    (tmp_path / "videos").mkdir()
    write_small_mover(tmp_path / "videos" / "a.mp4", RED)
    build_index(tmp_path / "videos", tmp_path / "index", ColourEncoder(), 2, "squash")
    index = Index(tmp_path / "index")
    top = index.ranked(np.array([1, 0, 0], np.float32), 1)[0]
    image = candidate_image(index.frame_image(top["frame"]), top["best_crop"])
    assert image.shape == (512, 512, 3)
    assert (image[..., 0].astype(int) - image[..., 1] > 100).any()  # the red square is visible


class ColourTexts(ColourEncoder):
    """Understands the questions "red" and "green"."""
    def encode_texts(self, texts):
        return np.array([{"red": [1, 0, 0], "green": [0, 1, 0]}[t] for t in texts], np.float32)


class ColourVerifier:
    """Says yes when the image really contains the named colour."""
    device = "cpu"

    def matches(self, query, images):
        channel = ["red", "green"].index(query)
        return any((i[..., channel].astype(int) - i[..., 1 - channel] > 100).any() for i in images)


def test_question_without_a_match_is_rejected_in_the_required_format(tmp_path):
    """Stage 3 failure: a search always has a best frame, even when nothing matches (Q14)."""
    (tmp_path / "videos").mkdir()
    write_small_mover(tmp_path / "videos" / "a.mp4", RED)
    build_index(tmp_path / "videos", tmp_path / "index", ColourTexts(), 2, "squash")
    index, encoder = Index(tmp_path / "index"), ColourTexts()
    queries = [{"id": "p", "text": "red"}, {"id": "demo", "text": "green"}]
    before, _ = answer_queries(queries, index, encoder)
    after, _ = answer_queries(queries, index, encoder, make_verifier=ColourVerifier)
    assert before[1]["status"] == "FOUND"  # the failure
    assert after[1] == {"id": "demo", "status": "NOT_FOUND"}
    assert after[0] == before[0]  # genuine answers do not change
    assert set(after[0]) == {"id", "status", "video_id", "time_s", "score"}
    assert before[0]["time_s"] == index.best(encoder.encode_texts(["red"])[0])[1]
    assert answer_queries([], index, encoder, make_verifier=ColourVerifier) == ([], [])


def test_check_stops_at_the_first_pass_and_looks_at_everything_before_rejecting():
    seen = []

    def ask(query, images):
        seen.extend(images)
        return np.array(images, np.float32)

    low = THRESHOLD - 1
    assert any_match(ask, "q", [low, THRESHOLD, low, low], chunk=1) and len(seen) == 2
    seen.clear()
    assert not any_match(ask, "q", [low] * 7, chunk=5) and len(seen) == 7


def test_patches_keep_every_pixel():
    images = torch.arange(2 * 64 * 64 * 3, dtype=torch.int64).reshape(2, 64, 64, 3) % 251
    patches = to_patches(images)
    assert patches.shape == (2 * 16, 3 * 2 * 16 * 16)
    first = ((patches[0].reshape(3, 2, 16, 16)[:, 0] + 1) * 127.5).round().long()
    assert torch.equal(first, images[0, :16, :16].permute(2, 0, 1))
    second = ((patches[1].reshape(3, 2, 16, 16)[:, 0] + 1) * 127.5).round().long()
    assert torch.equal(second, images[0, :16, 16:32].permute(2, 0, 1))


def test_parallel_indexing_gives_exactly_the_same_index(tmp_path, monkeypatch):
    monkeypatch.setattr(index_module, "WINDOW", 5)  # several background windows per video
    videos = tmp_path / "videos"
    videos.mkdir()
    write_small_mover(videos / "a.mp4", RED)
    (videos / "b.mp4").write_bytes(b"not a video")  # skipped, and must not shift the others
    write_video(videos / "c.mp4", [RED, GREEN, BLUE])
    for workers in (1, 4):
        build_index(videos, tmp_path / str(workers), ColourEncoder(), 2, "squash", batch_size=7,
                    workers=workers)
    one, four = Index(tmp_path / "1"), Index(tmp_path / "4")
    assert one.manifest["video_ids"] == four.manifest["video_ids"] == ["a", "c"]
    assert (tmp_path / "1/frames.bin").read_bytes() == (tmp_path / "4/frames.bin").read_bytes()
    for name in ("vectors", "view_frames", "view_boxes", "frame_videos", "times", "frame_offsets"):
        assert np.array_equal(getattr(one, name), getattr(four, name)), name


def test_parallel_helpers_keep_order_and_pass_on_errors():
    def slow_first(number):
        time.sleep(0.05 if number == 0 else 0)
        return number

    with ThreadPoolExecutor(4) as pool:
        assert list(ordered_map(pool, slow_first, range(10), ahead=4)) == list(range(10))
    assert list(in_background(iter(range(10)), ahead=2)) == list(range(10))

    def broken():
        yield 1
        raise ValueError("bad frame")

    items = in_background(broken(), ahead=2)
    assert next(items) == 1
    with pytest.raises(ValueError, match="bad frame"):
        next(items)


class ColourWords(ColourEncoder):
    """The vector of a text is the first colour it names."""
    def encode_texts(self, texts):
        colours = {"red": [1, 0, 0], "green": [0, 1, 0], "blue": [0, 0, 1]}
        return np.array([next(colours[w] for w in re.findall(r"[a-z]+", t.lower()) if w in colours)
                         for t in texts], np.float32)


def test_event_order_picks_the_moment_on_the_right_side(tmp_path):
    """Stage 4 failure: "the bus before the cyclist appears" returned the cyclist (Q22)."""
    (tmp_path / "videos").mkdir()
    write_video(tmp_path / "videos" / "a.mp4", [RED, BLUE, RED])
    write_video(tmp_path / "videos" / "b.mp4", [RED, GREEN, RED])  # never blue
    build_index(tmp_path / "videos", tmp_path / "index", ColourWords(), 2, "squash")
    index = Index(tmp_path / "index")
    queries = [{"id": "after", "text": "After the blue has gone, show a red scene."},
               {"id": "before", "text": "Show a red scene before the blue appears."}]
    after, before = answer_queries(queries, index, ColourWords())[0]
    assert after["video_id"] == before["video_id"] == "a"
    assert after["time_s"] >= 2 and before["time_s"] < 1
    plain, _ = answer_queries(queries, index, ColourWords(), event_order=False)
    assert plain[0]["time_s"] < 2  # without the order step, "after" is ignored


def test_order_questions_are_split_and_others_are_left_alone():
    assert split_order("Show a bus crossing, before the cyclist appears.") == (
        "Show a bus crossing.", "before", "The cyclist appears.")
    assert split_order("Right after bending down, show the man standing up.") == (
        "Show the man standing up.", "after", "Bending down.")
    for text in ("Find a red bus.", "Find a person standing before a mirror.", "", "after"):
        assert split_order(text) is None


def test_bad_inputs_fail_clearly(tmp_path):
    with pytest.raises(SystemExit):
        list_videos(tmp_path)
    (tmp_path / "q.json").write_text(json.dumps([{"id": "x"}]))
    with pytest.raises(SystemExit):
        load_queries(tmp_path / "q.json")
