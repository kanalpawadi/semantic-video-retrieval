"""Split questions about event order: "Show the bus before the cyclist appears"."""
import re

import numpy as np

NEAR = r"(?:(?:right|just|shortly|soon|immediately)\s+)?"
LEADING = re.compile(rf"^{NEAR}(after|once|before)\s+(.+?),\s*(?:then\s+)?(.+)$", re.I | re.S)
TRAILING = re.compile(rf"^(.+?),?\s+{NEAR}(after|once|before)\s+(.+)$", re.I | re.S)
EVENT_WORD = re.compile(r"\b(?:\w+(?:ing|ed|s)|is|are|was|were|has|have|had|gone|left|been)\b", re.I)


def split_order(text):
    """Return (wanted event, "after" or "before", other event), or None.

    "A person standing before a mirror" is not about time, so the other part must contain a word
    that looks like an event. When in doubt the question is searched as it is.
    """
    text = text.strip()
    if match := LEADING.match(text):
        relation, other, wanted = match.groups()
    elif match := TRAILING.match(text):
        wanted, relation, other = match.groups()
    else:
        return None
    other = other.rstrip(" .?!")
    wanted = wanted.rstrip(" .?!,")
    if len(wanted.split()) < 2 or not EVENT_WORD.search(other):
        return None
    relation = "before" if relation.lower() == "before" else "after"
    return wanted[0].upper() + wanted[1:] + ".", relation, other[0].upper() + other[1:] + "."


def order_scores(wanted, other, relation, frame_videos):
    """Score each frame for "wanted after other" or "wanted before other".

    A frame needs three things: it shows the wanted event, the same video shows the other event
    earlier (after) or later (before), and the other event is not what this frame shows.
    """
    best_on_side = np.full(len(other), other.min() - 1)  # nothing on that side: a poor score
    for video in np.unique(frame_videos):
        frames = np.flatnonzero(frame_videos == video)  # in time order
        if relation == "before":
            frames = frames[::-1]
        best_on_side[frames[1:]] = np.maximum.accumulate(other[frames])[:-1]
    return wanted + best_on_side - other
