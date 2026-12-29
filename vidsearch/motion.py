"""Find regions that differ from the usual background of a fixed camera."""
import cv2
import numpy as np

SMALL_WIDTH = 480      # differences are computed on a small copy of the frame
THRESHOLD = 28         # colour change, out of 255, that counts as different
MIN_AREA = 60          # smallest region, in small-copy pixels
MAX_BOXES = 8          # largest regions kept per frame
MIN_SIDE = 224         # smallest crop side in original pixels: the encoder's input size
CONTEXT = 1.5          # crop side relative to the region, to keep some surroundings


def shrink(frame):
    height, width = frame.shape[:2]
    size = (SMALL_WIDTH, max(1, round(height * SMALL_WIDTH / width)))
    return cv2.GaussianBlur(cv2.resize(frame, size, interpolation=cv2.INTER_AREA), (5, 5), 0)


def background_of(small_frames):
    """Per-pixel median over time: anything that moves drops out."""
    return np.median(np.stack(small_frames), axis=0).astype(np.int16)


def motion_boxes(small, background, frame_shape):
    """Return square (left, top, side) crops around changed regions, largest region first."""
    changed = np.abs(small.astype(np.int16) - background).max(axis=2) > THRESHOLD
    mask = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    mask = cv2.dilate(mask, np.ones((9, 5)))  # joins a person's head, body and legs
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    regions = sorted((s for s in stats[1:] if s[4] >= MIN_AREA), key=lambda s: -s[4])

    height, width = frame_shape[:2]
    scale = width / small.shape[1]
    boxes = []
    for x, y, w, h, _ in regions[:MAX_BOXES]:
        side = int(min(height, width, max(MIN_SIDE, CONTEXT * scale * max(w, h))))
        left = int(np.clip((x + w / 2) * scale - side / 2, 0, width - side))
        top = int(np.clip((y + h / 2) * scale - side / 2, 0, height - side))
        boxes.append((left, top, side))
    return boxes
